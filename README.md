##  Circuits for logical reasoning traces 
Recent studies have shown that Large Language Models (LLMs) can achieve strong logical reasoning performance by incorporating functional symbolic representations that abstractly describe graph traversal algorithms and step-by-step reasoning in few-shot learning settings.
However, it remains unclear how LLMs genuinely understand the abstract meaning of each reasoning step and the overall algorithm from only a limited number of demonstrations. This work aims to localize the attention heads responsible for individual reasoning steps and characterize the types of information transferred among them. We first align constituent reasoning steps with their corresponding token logits under a symbolic-aided Chain-of-Thought (CoT) prompting framework. Our analysis shows that token positions that steer the reasoning process are associated with low confidence scores caused by constraints on satisfying reasoning behavior patterns in demonstrations. We then adopt causal mediation analysis techniques to identify the attention heads responsible for these patterns. In addition, our findings indicate that LLMs retrieve factual and rule-based information for individual sub-reasoning tasks through specialized attention heads (approximately 3% total heads), whereas higher layers predominantly facilitate information integration and the emergence of global reasoning strategies (e.g., graph traversal algorithms) that coordinate multiple intermediate reasoning steps to solve the overall task.
 
 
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
