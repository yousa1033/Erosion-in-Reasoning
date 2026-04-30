# README
## 📁 Repository Structure

```Repository
├── Finance_R1-Distill_data_0.jsonl          # Financial reasoning dataset (JSONL format)
├── native_math_gpt-oss-120b-_sample_1000.jsonl  # Mathematical reasoning dataset (JSONL format)
│
├── batch_incremental_alignment_generated_co...py  # Batch reasoning chain generation with paper's prompt design
├── incremental_alignment_embedding.py           
│
├── analyze_initial_bias_distribution.py         # Validate initial bias distribution in theory
├── check_delta_squared_by_x.py                  # Verify the delta² scaling law
├── diagnose_t_cd2_per_trajectory_finance.py      # Analyze deviation trajectories and collapse points
├── plot_u_x_from_mean_folder_no_exceed_init...py # Visualization of theoretical model outputs
├── simulator_with_initial_bias.py               
```

---

## 1. Datasets (JSONL Files)
We provide two structured datasets for reproducing our experiments:
- `Finance_R1-Distill_data_0.jsonl`: Financial reasoning dataset, including questions, step-by-step ground-truth reasoning chains, and domain-specific constraints.
- `native_math_gpt-oss-120b-_sample_1000.jsonl`: Mathematical reasoning dataset, with problems and verified stepwise solutions.

Both datasets can be directly loaded to run LLM inference using the prompt design from our paper.

---

## 2. Generate Reasoning Chains with the Paper’s Prompt Design
Use the provided prompt templates in the paper with the datasets above to generate LLM reasoning chains.

You will need to configure your LLM API settings and input/output paths.

---

## 3. Calculate Deviation Accumulation
Once you have generated reasoning chains from the LLM, run the core alignment and deviation calculation script:
```bash
python batch_incremental_alignment_generated_cot.py
```
This script performs:
- Step-by-step alignment between generated and ground-truth reasoning steps
- Embedding-based semantic deviation measurement
- Computation of the full deviation accumulation trajectory for each problem

---

## 4. Theoretical Validation & Analysis Scripts
All remaining scripts are for validating the theoretical conclusions presented in the paper:
- `analyze_initial_bias_distribution.py`: Test the distribution of initial cognitive biases
- `check_delta_squared_by_x.py`: Verify the theoretical scaling law for deviation growth
- `diagnose_t_cd2_per_trajectory_finance.py`: Analyze collapse times and critical deviation thresholds
- `plot_u_x_from_mean_folder_no_exceed_init...py`: Visualize the model’s potential function and deviation evolution
- `simulator_with_initial_bias.py`: Run simulations of deviation accumulation under controlled initial bias

---

## ⚠️ Important Notes
- All **file paths** in the code are intentionally left empty by default.
- Before running any script, please manually configure:
  - Input paths (datasets / generated reasoning chains)
  - Output paths (results / logs / figures)
  - LLM API keys and model parameters (for generation scripts)

---

If you want,我可以帮你把上面的文件说明**按顺序整理成一个极简版使用流程**，方便用户照着一步步跑代码。需要吗？
