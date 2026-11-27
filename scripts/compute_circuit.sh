#!/usr/bin/bash
 

source ~/.bashrc
source ${HOME}/miniconda3/etc/profile.d/conda.sh
  
cd ~/circuits_for_lr_traces/
conda activate ./env_circuit_discorvery/ 
# ++++++++++++++++++++++++++++++

#  ------------------------------
# for MODEL in Qwen/Qwen3-30B-A3B Qwen/Qwen3-4B  Qwen/Qwen3-8B microsoft/phi-4   meta-llama/Llama-3.1-8B-Instruct;
for MODEL in meta-llama/Llama-3.1-8B-Instruct  ;
do   

	#  ------------------------------
	for PROMPT in  cotv1 cotv2 ;
	do   

	# --------------------------------
	# settings
	DATA_OUTPUT=./data/ap_eval/$PROMPT/
	PROMPT_FOLDER="./data/D_pair_eval/$PROMPT/"

	PATCH_FOLDER=${DATA_OUTPUT}/activation_patching_cie/
	PATH_PATCHING_OUTPUT=${DATA_OUTPUT}/path_patching/

	mkdir $DATA_OUTPUT
	mkdir $DATA_OUTPUT/logs/



		for OUTPUT_ID in rs_caused_by_ps rule_selection  premise_selection premise_selection_termination traversal_alg \
			previous_tok_premise_selection_termination \
			previous_tok_premise_selection \
			previous_tok_rs_caused_by_ps \
			previous_tok_rule_selection \
			previous_tok_traversal_alg \
		; 
		do     
			MODEL_NAME_ID=$(echo "$MODEL" | cut -d'/' -f2)
			
			if [[ $OUTPUT_ID == *"previous_tok"* ]]; then 
				PROMPT_PATH="${PROMPT_FOLDER}/${MODEL_NAME_ID}_clean_corrupt_prompt_lr_cma_${OUTPUT_ID}.json"
			else
				PROMPT_PATH="${PROMPT_FOLDER}/clean_corrupt_prompt_lr_cma_${OUTPUT_ID}.json"
			fi

			# python ./src/extract_cma_cie_mt.py --model_name $MODEL  \
			# 		--data_output_folder $DATA_OUTPUT \
			# 		--out_id $OUTPUT_ID \
			# 		--data_prompt_path $PROMPT_PATH \
			# 		--bsz 4 \
			# 		--no_cached_activation \
			# 		--filter_weak_corrupted_sample \
			# 2>&1 | tee  -a $DATA_OUTPUT/logs/compute_circuit.log

			python ./src/extract_cma_cie_mt.py --model_name $MODEL  \
					--data_output_folder $DATA_OUTPUT \
					--out_id $OUTPUT_ID \
					--data_prompt_path $PROMPT_PATH \
					--bsz 4 \
					--dump_cma_cie_mt \
					--no_cached_activation \
			2>&1 | tee  -a $DATA_OUTPUT/logs/compute_circuit.log
		done
	done
done





# --------------------------------
# settings
# DATA_OUTPUT=$DATA_OUTPUT

PATCH_FOLDER=${DATA_OUTPUT}/activation_patching_cie/
PATH_PATCHING_OUTPUT=${DATA_OUTPUT}/path_patching/

mkdir $DATA_OUTPUT
mkdir $DATA_OUTPUT/logs/

# --------------------------------
# path patching including prev tok 
for DATA_ID in   "symbv1" ;
do
	PROMPT_FOLDER=./data/D_pair_final/${DATA_ID}/
	# for MODEL in Qwen/Qwen3-30B-A3B Qwen/Qwen3-4B Qwen/Qwen3-8B   microsoft/phi-4  ;
	for MODEL in meta-llama/Llama-3.1-8B-Instruct    ;
	do  
		for OUTPUT_ID in \
			premise_selection_termination premise_selection rule_selection  traversal_alg  rs_caused_by_ps ;
		do     
			MODEL_NAME_ID=$(echo "$MODEL" | cut -d'/' -f2)
			PROMPT_PATH="${PROMPT_FOLDER}/clean_corrupt_prompt_lr_cma_${OUTPUT_ID}.json"

			python ./src/extract_cma_cie_mt.py --model_name $MODEL  \
					--data_output_folder ${PATH_PATCHING_OUTPUT}/${DATA_ID} \
					--out_id $OUTPUT_ID \
					--data_prompt_path $PROMPT_PATH \
					--head_roles_filter traversal_alg,premise_selection,premise_selection_termination,rule_selection,rs_caused_by_ps \
					--patch_folder $PATCH_FOLDER \
					--dump_cma_path_patching_mt		\
					--head_roles_by "logits" \
					--topk_heads 5  \
					--no_cached_activation \
					--patching_including_corrupt_prev_tok	\
					--bsz 4 \
			2>&1 | tee  -a $DATA_OUTPUT/logs/compute_path_circuit_${DATA_ID}_${MODEL_NAME_ID}_${OUTPUT_ID}.log
		done
	done
done
 
 

 