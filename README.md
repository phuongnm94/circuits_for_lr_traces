##  Circuits for logical reasoning traces 
Large Language Models (LLMs) achieve strong logical reasoning performance in few-shot settings when prompted with symbolic representations that abstractly describe step-by-step reasoning and graph traversal procedures. However, it remains unclear how LLMs internally carry out these reasoning steps and the overall procedure learned from only a few demonstrations. This work localizes the attention heads that are causally involved in individual reasoning steps under a family of symbolic-aided prompts and characterizes the information transferred among them. We first observe that the model is least confident at the tokens that steer the reasoning process. These tokens correspond to three decisions in each inference step: \textit{which premise to select, whether to stop selecting premises, and which rule to apply}. For each decision, a small set of attention heads acting at the decision position (approximately 3\% of all heads) restores most of the model's clean behavior when patched into a corrupted run and largely removes it when corrupted in a clean run. In contrast, the heads that read the relevant facts and rules from the context reside in earlier layers and contribute in a more distributed manner. We also identify heads that are sensitive to the order of reasoning steps in the demonstrations, which reflects the global reasoning strategy (e.g., graph traversal algorithm), although this effect is weaker and less consistent across models and prompt templates.
 
 
##  Data  
<!-- unzip the file `data.zip` to extract data. -->
The overview of data structure:
```
    .
    ├── LICENSE
    ├── README.md
    ├── data
    │   ├── D_pair
    │   │   ├── cotv1
    │   │   │   ├── ...
    │   │   │   ├── clean_corrupt_prompt_lr_cma_premise_selection.json
    │   │   │   ├── clean_corrupt_prompt_lr_cma_premise_selection_termination.json
    │   │   │   ├── clean_corrupt_prompt_lr_cma_rule_selection.json
    │   │   │   ├── clean_corrupt_prompt_lr_cma_traversal_alg.json
    │   │   │   ├── phi-4_clean_corrupt_prompt_lr_cma_previous_tok_premise_selection.json
    │   │   │   ├── phi-4_clean_corrupt_prompt_lr_cma_previous_tok_premise_selection_termination.json
    │   │   │   ├── phi-4_clean_corrupt_prompt_lr_cma_previous_tok_rule_selection.json
    │   │   │   └── phi-4_clean_corrupt_prompt_lr_cma_previous_tok_traversal_alg.json
    │   │   ├── cotv2
    │   │   └── symbv1
    │   │       ├── ...
    │   │       └── phi-4_clean_corrupt_prompt_lr_cma_previous_tok_traversal_alg.json
    │   ├── ProofWriter
    │   │   └── test.logiccotkb_prompting.json
    │   └── prontoQA
    │       └── dev.logiccotkb_prompting.json
    └── src
        ├── circuit_utils.py
        ├── evaluate.py
        ├── extract_cma_cie_mt.py
        ├── ...
        ├── infer_llm_base.py
        └── synthesize_lr_data.py
```
##  Python ENV 
Init python environment 
```cmd
    conda create --prefix=./env_circuit_discorvery  python=3.10
    conda activate ./env_circuit_discorvery 
    pip install -r requirements.txt
```

## Run 
1. Init environment follow the above step.
   ```commandline 
    conda activate ./env_circuit_discorvery/
   ```
2. Data peprocessing (done). 
   > **Note**: Bellow script to generate $D^{(pair)}$
    ```commandline
    python ./src/synthesize_lr_data.py 
    ``` 
3. Compute AIE matrix with Activation patching, and path patching 
    ```commandline
    bash scripts/compute_circuit.sh
    ``` 
4. Circuit evaluation. 
    ```commandline
    bash scripts/eval_circuit.sh
    ``` 
5. Knockout head. 
    ```commandline
    bash scripts/run_knockout_heads.sh
    ``` 
6. Circuit demo visualization. 
    ```commandline
    src/circuit_viz.ipynb
    ``` 
## Citation 
   
```bibtex 
```

## Licensing Information
MIT
