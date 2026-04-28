#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

# 尝试导入scipy用于统计检验
try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("警告: scipy未安装，正态性检验将使用简化方法。")

# 尝试导入语义编码库
try:
    from sentence_transformers import SentenceTransformer
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False
    print("警告: sentence-transformers未安装，将使用基于词汇的相似度。")
    print("安装命令: pip install sentence-transformers")

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class TextSegmenter:
    """文本分段器"""
    
    @staticmethod
    def segment_by_sentences(text: str) -> List[str]:
        """按句子分段"""
        # 移除LaTeX标记以便更好地分割
        text_clean = re.sub(r'\\[a-zA-Z]+\{[^}]*\}', '', text)
        text_clean = re.sub(r'\$[^$]+\$', '', text_clean)
        text_clean = re.sub(r'\\\[.*?\\\]', '', text_clean, flags=re.DOTALL)
        
        # 按句号、问号、感叹号分割
        sentences = re.split(r'[.!?]\s+', text_clean)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences


class SemanticMatcher:
    """语义匹配器（支持逐句embedding和拼接）"""
    
    _model = None
    _model_name = 'all-MiniLM-L6-v2'
    
    @classmethod
    def get_model(cls):
        """获取或初始化模型"""
        if not SEMANTIC_AVAILABLE:
            return None
        if cls._model is None:
            try:
                print("正在加载语义编码模型...")
                cls._model = SentenceTransformer(cls._model_name)
                print("模型加载完成！")
            except Exception as e:
                print(f"无法加载语义模型: {e}")
                return None
        return cls._model
    
    @classmethod
    def encode_sentences(cls, sentences: List[str]) -> Optional[np.ndarray]:
        """批量编码句子列表，返回embedding矩阵"""
        model = cls.get_model()
        if model is None:
            return None
        try:
            embeddings = model.encode(sentences, convert_to_numpy=True, 
                                    show_progress_bar=True, batch_size=32)
            return embeddings
        except Exception as e:
            print(f"编码错误: {e}")
            return None
    
    @classmethod
    def semantic_similarity(cls, text1: str, text2: str) -> float:
        """计算语义相似度（用于单次匹配）"""
        model = cls.get_model()
        if model is not None:
            try:
                embeddings = model.encode([text1, text2], convert_to_numpy=True)
                # 计算余弦相似度
                dot_product = np.dot(embeddings[0], embeddings[1])
                norm1 = np.linalg.norm(embeddings[0])
                norm2 = np.linalg.norm(embeddings[1])
                if norm1 == 0 or norm2 == 0:
                    return 0.0
                return float(dot_product / (norm1 * norm2))
            except Exception as e:
                print(f"语义相似度计算错误: {e}")
        
        # 降级到词汇相似度
        return SemanticMatcher.vocab_similarity(text1, text2)
    
    @staticmethod
    def vocab_similarity(text1: str, text2: str) -> float:
        """基于词汇的相似度（Jaccard）"""
        words1 = set(re.findall(r'\b\w+\b', text1.lower()))
        words2 = set(re.findall(r'\b\w+\b', text2.lower()))
        
        if not words1 and not words2:
            return 1.0
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        return intersection / union if union > 0 else 0.0
    
    @staticmethod
    def cosine_similarity_from_embeddings(emb1: np.ndarray, emb2: np.ndarray) -> float:
        """从embedding向量计算余弦相似度"""
        if emb1.shape != emb2.shape:
            raise ValueError(f"Embedding形状不匹配: {emb1.shape} vs {emb2.shape}")
        
        # 计算余弦相似度
        dot_product = np.dot(emb1, emb2)
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
    @staticmethod
    def concatenate_embeddings(embeddings: List[np.ndarray], method: str = 'mean') -> np.ndarray:
        if not embeddings:
            raise ValueError("embeddings列表不能为空")
        
        if method == 'mean':
            # 取平均（保持原始维度）
            return np.mean(embeddings, axis=0)
        elif method == 'sum':
            # 求和
            return np.sum(embeddings, axis=0)
        elif method == 'concat':
            # 直接拼接（维度会变成原来的n倍）
            return np.concatenate(embeddings, axis=0)
        else:
            raise ValueError(f"未知的拼接方法: {method}")


class IncrementalAlignmentAnalyzer:
    def __init__(self, reference_text: str, target_text: str, embedding_method: str = 'mean'):
        self.reference_text = reference_text
        self.target_text = target_text
        self.embedding_method = embedding_method  # 'mean', 'sum', 'concat'
        
        # 将参考文本（cot_doubao）按句子分割
        self.reference_sentences = TextSegmenter.segment_by_sentences(reference_text)
        
        # 将目标文本（cot_baseline）按句子分割
        self.target_sentences = TextSegmenter.segment_by_sentences(target_text)
        
        # 对齐结果：[(ref_idx, target_idx, similarity, matched_text), ...]
        self.alignment = []
        
        # 累积差异度序列
        self.cumulative_differences = []
        
        # 预计算的embedding（避免重复编码）
        self.reference_embeddings = None
        self.target_embeddings = None
        self.matched_embeddings = []  # 匹配到的目标句子的embedding
        
        # 布朗运动检验结果
        self.bm_test_result = None
        self.bm_fit_result = None
    
    def precompute_embeddings(self):
        if not SEMANTIC_AVAILABLE:
            print("警告: 语义编码不可用，无法预计算embedding")
            return
        
        print("\n预计算所有句子的embedding...")
        print(f"参考文本: {len(self.reference_sentences)} 句")
        self.reference_embeddings = SemanticMatcher.encode_sentences(self.reference_sentences)
        
        print(f"目标文本: {len(self.target_sentences)} 句")
        self.target_embeddings = SemanticMatcher.encode_sentences(self.target_sentences)
        
        if self.reference_embeddings is not None and self.target_embeddings is not None:
            print(f"Embedding维度: {self.reference_embeddings.shape[1]}")
            print("预计算完成！\n")
        else:
            print("警告: 部分embedding计算失败\n")
    
    def align_sentences(self):
        print(f"\n开始对齐...")
        print(f"参考文本（cot_doubao）: {len(self.reference_sentences)} 句")
        print(f"目标文本（cot_baseline）: {len(self.target_sentences)} 句\n")
        
        used_target_indices = set()  # 记录已使用的目标句子索引
        
        for ref_idx, ref_sentence in enumerate(self.reference_sentences):
            print(f"处理参考句子 {ref_idx + 1}/{len(self.reference_sentences)}: {ref_sentence[:60]}...")
            
            # 在未使用的目标句子中寻找最佳匹配
            best_idx = -1
            best_sim = -1.0
            best_text = ""
            best_embedding = None
            
            # 如果已预计算embedding，使用embedding计算相似度
            if self.reference_embeddings is not None and self.target_embeddings is not None:
                ref_emb = self.reference_embeddings[ref_idx]
                
                for target_idx, target_sentence in enumerate(self.target_sentences):
                    if target_idx in used_target_indices:
                        continue
                    
                    target_emb = self.target_embeddings[target_idx]
                    sim = SemanticMatcher.cosine_similarity_from_embeddings(ref_emb, target_emb)
                    
                    if sim > best_sim:
                        best_sim = sim
                        best_idx = target_idx
                        best_text = target_sentence
                        best_embedding = target_emb
            else:
                # 降级到文本相似度
                for target_idx, target_sentence in enumerate(self.target_sentences):
                    if target_idx in used_target_indices:
                        continue
                    
                    sim = SemanticMatcher.semantic_similarity(ref_sentence, target_sentence)
                    if sim > best_sim:
                        best_sim = sim
                        best_idx = target_idx
                        best_text = target_sentence
            
            if best_idx >= 0:
                used_target_indices.add(best_idx)
                self.alignment.append((ref_idx, best_idx, best_sim, best_text))
                if best_embedding is not None:
                    self.matched_embeddings.append(best_embedding)
                else:
                    # 如果没有预计算，尝试编码
                    if SEMANTIC_AVAILABLE:
                        model = SemanticMatcher.get_model()
                        if model:
                            emb = model.encode([best_text], convert_to_numpy=True)[0]
                            self.matched_embeddings.append(emb)
                        else:
                            self.matched_embeddings.append(None)
                    else:
                        self.matched_embeddings.append(None)
                print(f"  → 匹配到目标句子 {best_idx + 1}: 相似度={best_sim:.4f}")
            else:
                self.alignment.append((ref_idx, -1, 0.0, ""))
                self.matched_embeddings.append(None)
                print(f"  → 未找到匹配")
        
        print(f"\n对齐完成！共 {len(self.alignment)} 个对齐对\n")
    
    def compute_incremental_differences(self):
        print("计算累积差异度（使用逐句embedding拼接）...\n")
        
        # 确保已预计算embedding
        if self.reference_embeddings is None:
            print("警告: 参考文本embedding未预计算，尝试计算...")
            self.precompute_embeddings()
        
        if self.reference_embeddings is None:
            print("错误: 无法计算embedding，使用文本相似度降级方案")
            # 降级到原始方法
            for i in range(1, len(self.reference_sentences) + 1):
                ref_cumulative = ' '.join(self.reference_sentences[:i])
                matched_targets = []
                for j in range(i):
                    if j < len(self.alignment) and self.alignment[j][1] >= 0:
                        matched_targets.append(self.alignment[j][3])
                target_cumulative = ' '.join(matched_targets) if matched_targets else ""
                
                if target_cumulative:
                    similarity = SemanticMatcher.semantic_similarity(ref_cumulative, target_cumulative)
                    difference = 1.0 - similarity
                else:
                    difference = 1.0
                
                self.cumulative_differences.append(difference)
                print(f"累积到第 {i} 句: 差异度={difference:.6f}")
            return
        
        for i in range(1, len(self.reference_sentences) + 1):
            # 获取前i句的reference embedding
            ref_embs = [self.reference_embeddings[j] for j in range(i)]
            
            # 获取前i句匹配到的target embedding
            matched_embs = []
            for j in range(i):
                if j < len(self.matched_embeddings) and self.matched_embeddings[j] is not None:
                    matched_embs.append(self.matched_embeddings[j])
            
            if not matched_embs:
                # 如果没有匹配的embedding，差异度为1
                difference = 1.0
            else:
                # 拼接embedding（使用指定方法）
                ref_concatenated = SemanticMatcher.concatenate_embeddings(
                    ref_embs, method=self.embedding_method
                )
                target_concatenated = SemanticMatcher.concatenate_embeddings(
                    matched_embs, method=self.embedding_method
                )
                
                # 计算余弦相似度
                similarity = SemanticMatcher.cosine_similarity_from_embeddings(
                    ref_concatenated, target_concatenated
                )
                difference = 1.0 - similarity
            
            self.cumulative_differences.append(difference)
            
            print(f"累积到第 {i} 句:")
            print(f"  参考句子数: {i}")
            print(f"  匹配句子数: {len(matched_embs)}")
            print(f"  差异度: {difference:.6f}")
            print()
    
    def visualize_alignment(self, save_path: str = None, include_brownian: bool = True):
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        ax1, ax2, ax3, ax4 = axes[0], axes[1], axes[2], axes[3]
        
        fig.suptitle('增量语义对齐与逐步差异对比（逐句Embedding拼接）', fontsize=16, fontweight='bold')
        
        # 1. 对齐相似度
        if self.alignment:
            similarities = [a[2] for a in self.alignment]
            positions = range(1, len(similarities) + 1)
            ax1.plot(positions, similarities, 'b-o', linewidth=2, markersize=6, alpha=0.7)
            ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='阈值=0.5')
            ax1.set_xlabel('参考句子序号（cot_doubao）')
            ax1.set_ylabel('语义相似度')
            ax1.set_title('每个参考句子的最佳匹配相似度')
            ax1.set_ylim([0, 1])
            ax1.grid(True, alpha=0.3)
            ax1.legend()
        
        # 2. 对齐映射关系
        if self.alignment:
            ref_indices = [a[0] for a in self.alignment if a[1] >= 0]
            target_indices = [a[1] for a in self.alignment if a[1] >= 0]
            similarities = [a[2] for a in self.alignment if a[1] >= 0]
            
            if ref_indices and target_indices:
                scatter = ax2.scatter(target_indices, ref_indices, c=similarities,
                                     cmap='RdYlGn', s=100, alpha=0.7,
                                     edgecolors='black', linewidths=1.5,
                                     vmin=0, vmax=1)
                ax2.plot(target_indices, ref_indices, 'b-', linewidth=1, alpha=0.3)
                ax2.set_xlabel('目标句子索引（cot_baseline）')
                ax2.set_ylabel('参考句子索引（cot_doubao）')
                ax2.set_title('对齐映射关系（颜色=相似度）')
                ax2.grid(True, alpha=0.3)
                plt.colorbar(scatter, ax=ax2, label='语义相似度')
        
        # 3. 累积差异度演化
        if self.cumulative_differences:
            positions = range(1, len(self.cumulative_differences) + 1)
            ax3.plot(positions, self.cumulative_differences, 'r-o', 
                    linewidth=2, markersize=6, alpha=0.7, label='累积差异度')
            ax3.fill_between(positions, self.cumulative_differences, alpha=0.3)
            ax3.set_xlabel('累积句子数（从第1句到第N句）')
            ax3.set_ylabel('差异度')
            ax3.set_title(f'累积差异度演化（Embedding拼接方法: {self.embedding_method}）\n（第1句 → 第1+2句 → ... → 第1+2+...+N句）')
            ax3.set_ylim([0, 1])
            ax3.grid(True, alpha=0.3)
            ax3.legend()
        
        # 4. 差异度增量（每增加一句的差异度变化）
        if len(self.cumulative_differences) > 1:
            increments = np.diff(self.cumulative_differences)
            positions = range(2, len(self.cumulative_differences) + 1)
            colors = ['green' if inc < 0 else 'red' for inc in increments]
            ax4.bar(positions, increments, color=colors, alpha=0.6, edgecolor='black')
            ax4.axhline(y=0, color='k', linestyle='-', linewidth=1)
            ax4.set_xlabel('累积句子数')
            ax4.set_ylabel('差异度增量')
            ax4.set_title('每增加一句的差异度变化\n（绿色=减少，红色=增加）')
            ax4.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"可视化图表已保存到: {save_path}")
        else:
            plt.show()
    
    def print_alignment_details(self, max_display: int = 10):
        """打印对齐详情"""
        print("\n" + "="*80)
        print("对齐详情")
        print("="*80)
        
        for i, (ref_idx, target_idx, sim, matched_text) in enumerate(self.alignment[:max_display]):
            print(f"\n对齐 {i+1}:")
            print(f"  参考句子 {ref_idx+1} (cot_doubao):")
            ref_sent = self.reference_sentences[ref_idx]
            print(f"    {ref_sent[:100]}{'...' if len(ref_sent) > 100 else ''}")
            
            if target_idx >= 0:
                print(f"  匹配句子 {target_idx+1} (cot_baseline): 相似度={sim:.4f}")
                print(f"    {matched_text[:100]}{'...' if len(matched_text) > 100 else ''}")
            else:
                print(f"  未找到匹配")
        
        if len(self.alignment) > max_display:
            print(f"\n... (还有 {len(self.alignment) - max_display} 个对齐)")
        
        print("\n" + "="*80)
    
    def find_stable_point(self, threshold: float = 0.001) -> int:
        if len(self.cumulative_differences) < 2:
            return len(self.cumulative_differences)
        
        # 计算增量的绝对值
        increments = np.abs(np.diff(self.cumulative_differences))
        
        # 从后往前找，找到第一个变化大于阈值的位置
        for i in range(len(increments) - 1, -1, -1):
            if increments[i] > threshold:
                return i + 2  # 返回该点之后的位置（包含该点）
        
        # 如果所有点都稳定，返回第一个点
        return 1
    
    
    def analyze_stability(self):
        """分析累积差异度的稳定性"""
        if not self.cumulative_differences:
            print("错误: 请先计算累积差异度")
            return
        
        print("\n" + "="*80)
        print("累积差异度稳定性分析")
        print("="*80)
        
        increments = np.abs(np.diff(self.cumulative_differences))
        
        # 计算滑动窗口内的平均变化
        window_size = min(5, len(increments) // 3)
        if window_size > 0:
            rolling_avg = []
            for i in range(len(increments) - window_size + 1):
                rolling_avg.append(np.mean(increments[i:i+window_size]))
            
            # 找到变化开始变小的位置
            threshold = np.mean(increments) * 0.5  # 阈值设为平均变化的一半
            stable_idx = None
            for i in range(len(rolling_avg) - 1, -1, -1):
                if rolling_avg[i] > threshold:
                    stable_idx = i + window_size
                    break
            
            print(f"\n变化分析:")
            print(f"  平均增量绝对值: {np.mean(increments):.6f}")
            print(f"  最大增量绝对值: {np.max(increments):.6f}")
            print(f"  最小增量绝对值: {np.min(increments):.6f}")
            
            if stable_idx:
                print(f"\n稳定性检测:")
                print(f"  在句子 {stable_idx} 之后，增量变化显著减小")
                print(f"  句子 {stable_idx} 之前的平均增量: {np.mean(increments[:stable_idx]):.6f}")
                print(f"  句子 {stable_idx} 之后的平均增量: {np.mean(increments[stable_idx:]):.6f}")
                print(f"  变化比例: {np.mean(increments[stable_idx:]) / np.mean(increments[:stable_idx]):.2%}")
            else:
                print(f"\n未检测到明显的稳定点")
        
        # 显示每个位置的增量
        print(f"\n逐句增量变化:")
        for i in range(min(20, len(increments))):
            sign = "+" if np.diff(self.cumulative_differences)[i] > 0 else "-"
            print(f"  句子 {i+1} → {i+2}: {sign}{abs(increments[i]):.6f}")
        
        if len(increments) > 20:
            print(f"  ... (还有 {len(increments) - 20} 个增量)")
        
        print("\n" + "="*80)
    
    def print_cumulative_summary(self):
        """打印累积差异度摘要"""
        print("\n" + "="*80)
        print("累积差异度摘要")
        print("="*80)
        
        if not self.cumulative_differences:
            print("尚未计算累积差异度")
            return
        
        print(f"\n累积差异度统计:")
        print(f"  初始差异度（第1句）: {self.cumulative_differences[0]:.4f}")
        print(f"  最终差异度（全部）: {self.cumulative_differences[-1]:.4f}")
        print(f"  平均差异度: {np.mean(self.cumulative_differences):.4f}")
        print(f"  最大差异度: {np.max(self.cumulative_differences):.4f}")
        print(f"  最小差异度: {np.min(self.cumulative_differences):.4f}")
        print(f"  标准差: {np.std(self.cumulative_differences):.4f}")
        
        if len(self.cumulative_differences) > 1:
            increments = np.diff(self.cumulative_differences)
            print(f"\n差异度变化:")
            print(f"  平均增量: {np.mean(increments):.4f}")
            print(f"  增加次数: {sum(1 for inc in increments if inc > 0)}")
            print(f"  减少次数: {sum(1 for inc in increments if inc < 0)}")
            print(f"  不变次数: {sum(1 for inc in increments if inc == 0)}")
        
        print(f"\nEmbedding拼接方法: {self.embedding_method}")
        print("\n" + "="*80)
    
    def export_results(self, output_file: str):
        """导出结果到文件"""
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("增量语义对齐与逐步差异对比结果（逐句Embedding拼接版本）\n")
            f.write("="*80 + "\n\n")
            f.write(f"Embedding拼接方法: {self.embedding_method}\n\n")
            
            # 对齐详情
            f.write("对齐详情\n")
            f.write("-"*80 + "\n\n")
            for i, (ref_idx, target_idx, sim, matched_text) in enumerate(self.alignment):
                f.write(f"对齐 {i+1}:\n")
                f.write(f"  参考句子 {ref_idx+1} (cot_doubao):\n")
                f.write(f"    {self.reference_sentences[ref_idx]}\n\n")
                
                if target_idx >= 0:
                    f.write(f"  匹配句子 {target_idx+1} (cot_baseline): 相似度={sim:.4f}\n")
                    f.write(f"    {matched_text}\n\n")
                else:
                    f.write(f"  未找到匹配\n\n")
            
            # 累积差异度
            f.write("\n累积差异度序列\n")
            f.write("-"*80 + "\n\n")
            for i, diff in enumerate(self.cumulative_differences):
                f.write(f"累积到第 {i+1} 句: 差异度 = {diff:.6f}\n")
        
        print(f"结果已导出到: {output_file}")


def main():
    """主函数"""
    # 读取文件
    print("="*80)
    print("增量语义对齐与逐步差异对比分析（逐句Embedding拼接版本）")
    print("="*80)
    
    with open('cot_doubao', 'r', encoding='utf-8') as f:
        reference_text = f.read()
    
    with open('cot_finance', 'r', encoding='utf-8') as f:
        target_text = f.read()
    
    # 创建分析器（embedding_method: 'mean', 'sum', 'concat'）
    # 'mean': 取平均（推荐，保持维度）
    # 'sum': 求和
    # 'concat': 直接拼接（维度会变化）
    analyzer = IncrementalAlignmentAnalyzer(reference_text, target_text, embedding_method='mean')
    
    # 预计算所有句子的embedding
    analyzer.precompute_embeddings()
    
    # 执行对齐
    analyzer.align_sentences()
    
    # 计算累积差异度（使用逐句embedding拼接）
    analyzer.compute_incremental_differences()
    
    # 打印详情
    analyzer.print_alignment_details(max_display=15)
    analyzer.print_cumulative_summary()
    
    # 稳定性分析
    analyzer.analyze_stability()
    
    
    # 可视化
    print("\n正在生成可视化图表...")
    analyzer.visualize_alignment(save_path='incremental_alignment_embedding.png')
    
    # 导出结果
    analyzer.export_results('incremental_alignment_embedding_result.txt')
    
    print("\n分析完成！")


if __name__ == '__main__':
    main()

