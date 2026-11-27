
source ~/.bashrc
source ${HOME}/miniconda3/etc/profile.d/conda.sh
  
cd ~/circuits_for_lr_traces/
conda activate ./env_circuit_discorvery/ 
# ++++++++++++++++++++++++++++++ 


 
# --------------------------------
PATH_AIE_MT="./data/ap_final/symbv1/activation_patching_cie/"
PROMPT_FOLDER="./data/D_pair_eval/"
DATA_OUTPUT=${PATH_AIE_MT}/../circuit_eval/

mkdir ${DATA_OUTPUT}/logs/

for DATA_ID in symbv1 cotv1 cotv2;
do   
	PROMPT_FOLDER_TYPE="${PROMPT_FOLDER}/${DATA_ID}/"

	for OUTPUT_ID in \
        rs_caused_by_ps rule_selection  premise_selection premise_selection_termination traversal_alg \
        previous_tok_premise_selection_termination \
		previous_tok_rs_caused_by_ps \
		previous_tok_premise_selection \
		previous_tok_rule_selection \
		previous_tok_traversal_alg \
		traversal_alg \
		;
	do  
        # for MODEL in Qwen/Qwen3-30B-A3B Qwen/Qwen3-4B  Qwen/Qwen3-8B microsoft/phi-4   meta-llama/Llama-3.1-8B-Instruct;
        for MODEL in meta-llama/Llama-3.1-8B-Instruct  ;
        do   
			MODEL_NAME_ID=$(echo "$MODEL" | cut -d'/' -f2)
	
			if [[ $OUTPUT_ID == *"previous_tok"* ]]; then 
				PROMPT_PATH="${PROMPT_FOLDER_TYPE}/${MODEL_NAME_ID}_clean_corrupt_prompt_lr_cma_${OUTPUT_ID}.json"
			else
				PROMPT_PATH="${PROMPT_FOLDER_TYPE}/clean_corrupt_prompt_lr_cma_${OUTPUT_ID}.json"
			fi

			python ./src/extract_cma_cie_mt.py --model_name $MODEL  \
					--data_output_folder $DATA_OUTPUT/${DATA_ID}/ \
					--out_id $OUTPUT_ID \
					--eval_sufficient_circuit \
					--eval_necessity_circuit \
					--patch_folder $PATH_AIE_MT \
					--head_roles_by "logits" \
					--data_prompt_path $PROMPT_PATH \
					--max_topk_heads 30 \
					--max_topk_heads_step 1 \
					--no_cached_activation \
            2>&1 | tee  -a ${DATA_OUTPUT}/logs/run_circuit_eval.log

			# continue run until top-50 heads (~3% heads with 14B model) 
			if [[ $MODEL_NAME_ID == "phi-4" || $MODEL_NAME_ID == "Qwen3-30B-A3B" ]]; then
				sleep 5m

				python ./src/extract_cma_cie_mt.py --model_name $MODEL  \
						--data_output_folder $DATA_OUTPUT/${DATA_ID}/ \
						--out_id $OUTPUT_ID \
						--eval_sufficient_circuit \
						--eval_necessity_circuit \
						--patch_folder $PATH_AIE_MT \
						--head_roles_by "logits" \
						--data_prompt_path $PROMPT_PATH \
						--max_topk_heads 50 \
						--max_topk_heads_step 2 \
						--no_cached_activation \
				2>&1 | tee  -a ${DATA_OUTPUT}/logs/run_circuit_eval.log
			fi

		done
		 
	done
done
  
