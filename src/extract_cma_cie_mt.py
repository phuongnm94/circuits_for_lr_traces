import argparse
import json
import logging
import re
import sys
from collections import OrderedDict
from transformers import AutoTokenizer, AutoModelForCausalLM
import os
import torch
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from circuit_utils import compute_activation_mt_for_logical_reasoning_all_pos, is_weak_corrupted_pair, rerank_first_eval, reshape_indirect_mt_logits
import glob

from circuit_utils import check_recently_modified_file, compute_activation_mt_for_logical_reasoning, compute_activation_mt_with_emitter_patched_heads, \
	compute_indirect_mt_for_logical_reasoning, compute_path_patching_score_for_logical_reasoning, config_log, eval_patch_circuit, \
		get_head_roles_by_logits, viz_heatmap_head_effect
 
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from circuit_utils import get_head_roles

def eval_circuit(args):

	data_output_folder = args.data_output_folder
	out_id = args.out_id #  "rule_selection_patch_prev_tok" 
	model_name = args.model_name
	data_prompt_path = args.data_prompt_path

	print(args)


	top_k_head= args.topk_heads
	model_name_id= model_name.split('/')[-1]
	data_ouput_id_folder = f"{data_output_folder}/{model_name_id}_{out_id}"

	os.makedirs(data_ouput_id_folder, exist_ok=True)
	json.dump(args, open(f'{data_ouput_id_folder}/run_config.json', 'wt'), default=vars, indent=1)
	print(args)

	if check_recently_modified_file(f"{data_ouput_id_folder}/run.log", second_limitation=3):
		print(f"- Skip this {data_ouput_id_folder}, setting is running ... ")
		return 
	
	config_log(data_ouput_id_folder, logging) 

	model_dtype = torch.bfloat16
	tokenizer = AutoTokenizer.from_pretrained(model_name, add_eos_token=False)
	tokenizer.pad_token= tokenizer.eos_token
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

	model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=model_dtype).to(device)
	model.eval() 

	MODEL_CONFIG={"n_heads":model.config.num_attention_heads, # number query heads 
					"n_layers":model.config.num_hidden_layers,
					"resid_dim":model.config.hidden_size,

					"head_dim": model.config.head_dim if "microsoft/phi" not in model_name else model.config.hidden_size // model.config.num_attention_heads,
					"num_key_value_heads":model.config.num_key_value_heads, # number key/value heads 

					"name_or_path":model.config._name_or_path,
					"attn_hook_names":[f'model.layers.{layer}.self_attn.o_proj' for layer in range(model.config.num_hidden_layers)],
					"layer_hook_names":[f'model.layers.{layer}' for layer in range(model.config.num_hidden_layers)],
					"prepend_bos":False}

	model_config = MODEL_CONFIG
	
	# compute compute_activation_mt
	if args.eval_sufficient_circuit:
		clean_activations = compute_activation_mt_for_logical_reasoning(
			model, tokenizer, MODEL_CONFIG, data_ouput_id_folder,  
			data_prompt_path=data_prompt_path,
			prompt_type='clean',
			cached=not args.no_cached_activation
			)
	if args.eval_necessity_circuit:
		corrupt_activations = compute_activation_mt_for_logical_reasoning(
			model, tokenizer, MODEL_CONFIG, data_ouput_id_folder,  
			data_prompt_path=data_prompt_path,
			prompt_type='corrupt',
			cached=not args.no_cached_activation
			)

	if args.head_roles_by == 'logits':
		get_head_roles_fn = get_head_roles_by_logits
	elif args.head_roles_by == 'prob':
		get_head_roles_fn = get_head_roles
	else:
		get_head_roles_fn = None

	combine_head_roles = [] 
	if args.first_circuit_eval_path is not None: 
		all_files_eval_reading_head = glob.glob(args.first_circuit_eval_path)
		if len(all_files_eval_reading_head) == 0:
			print("[---] no evaluated found.", args.first_circuit_eval_path )
			sys.exit(0)
		head_reranks = rerank_first_eval(model_name =model_name, role_check=args.head_roles_filter, all_files_eval_reading_head=all_files_eval_reading_head)
		checking_topk_heads = [e for e in range(1, len(head_reranks),1)] 
		for e in head_reranks: 
			combine_head_roles.append(e)

	elif args.head_roles_filter is not None:
		roles = args.head_roles_filter.split(",")
		head_role_by_ap, heads_role_by_prev_tok, heads_role_by_causal_span = get_head_roles_fn(model_name=model_name, topk=top_k_head, roles=roles,
																								patch_folder=args.patch_folder,  )
		print(len(head_role_by_ap), head_role_by_ap)
		# decision heads
		for lr_head in head_role_by_ap.keys():
			lr_head_indexes = (int(lr_head.split("-")[0]), int(lr_head.split("-")[1]))
			if lr_head_indexes not in combine_head_roles:
				combine_head_roles.append(lr_head_indexes)
		
		checking_topk_heads = [len(combine_head_roles)]
	else:
		if args.max_topk_heads is not None:
			checking_topk_heads = [e for e in range(0, args.max_topk_heads, args.max_topk_heads_step)]
		else:
			checking_topk_heads = [top_k_head]
		roles=[out_id.replace("previous_tok_", "")] 
		head_role_by_ap, heads_role_by_prev_tok, heads_role_by_causal_span = get_head_roles_fn(model_name=model_name, topk=checking_topk_heads[-1], roles=roles,
																								patch_folder=args.patch_folder,  )
		print(len(head_role_by_ap), head_role_by_ap)

		# roles=[out_id.replace("_id1num", "").replace("previous_tok_", "")] 
		# head_role_by_ap, heads_role_by_prev_tok, heads_role_by_causal_span = get_head_roles(model_name=model_name, topk=args.max_topk_heads, roles=roles)
		if "previous_tok_" not in out_id:
			# reading heads
			for read_head in heads_role_by_causal_span.keys():
				read_head_indexes = (int(read_head.split("-")[0]), int(read_head.split("-")[1]))
				if read_head_indexes not in combine_head_roles:
					combine_head_roles.append(read_head_indexes)
					
		else:
			# decision heads
			for decision_head in heads_role_by_prev_tok.keys():
				decision_head_indexes = (int(decision_head.split("-")[0]), int(decision_head.split("-")[1]))
				if decision_head_indexes not in combine_head_roles:
					combine_head_roles.append(decision_head_indexes)
		

	for top_k_head in checking_topk_heads:
		LR_head_indexes = combine_head_roles[:top_k_head]
		print(LR_head_indexes)

		if args.eval_sufficient_circuit: 
			result_file = f"{data_ouput_id_folder}/sufficient_scores_top{top_k_head}.pt"
			if not os.path.exists(result_file):
				sufficient_scores, logits_results = eval_patch_circuit(
					model, tokenizer, MODEL_CONFIG, clean_activations, data_ouput_id_folder,  
					data_prompt_path=data_prompt_path, circuit=LR_head_indexes,
					patch_on_clean_fw_pass=False,
					_batch_size=args.bsz
					) 
				torch.save((sufficient_scores, LR_head_indexes, logits_results), result_file) 

		if args.eval_necessity_circuit:
			result_file = f"{data_ouput_id_folder}/necessity_scores_top{top_k_head}.pt"
			if not os.path.exists(result_file):
				sufficient_scores, logits_results = eval_patch_circuit(
					model, tokenizer, MODEL_CONFIG, corrupt_activations, data_ouput_id_folder,  
					data_prompt_path=data_prompt_path, circuit=LR_head_indexes,
					patch_on_clean_fw_pass=True,
					_batch_size=args.bsz
					) 
				torch.save((sufficient_scores, LR_head_indexes, logits_results), result_file) 
  
def filter_weak_corrupted_sample(args):
 
	data_output_folder = args.data_output_folder
	out_id = args.out_id #  "rule_selection_patch_prev_tok" 
	model_name = args.model_name
	data_prompt_path = args.data_prompt_path
 
	print(args)
 
 
	model_name_id= model_name.split('/')[-1]
	data_ouput_id_folder = f"{data_output_folder}/activation_patching_cie/patch_{model_name_id}_{out_id}/"
	os.makedirs(data_ouput_id_folder, exist_ok=True)
	json.dump(args, open(f'{data_ouput_id_folder}/run_config.json', 'wt'), default=vars, indent=1)
	print(args)
 
	if check_recently_modified_file(f"{data_ouput_id_folder}/run.log", second_limitation=5):
		print(f"- Skip this {data_ouput_id_folder}, setting is running ... ")
		return  
	
	config_log(data_ouput_id_folder, logging) 
 
	model_dtype = torch.bfloat16
	tokenizer = AutoTokenizer.from_pretrained(model_name, add_eos_token=False)
	tokenizer.pad_token= tokenizer.eos_token
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 
	model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=model_dtype).to(device)
	model.eval() 
 
	MODEL_CONFIG={"n_heads":model.config.num_attention_heads, # number query heads 
					"n_layers":model.config.num_hidden_layers,
					"resid_dim":model.config.hidden_size,
 
					"head_dim": model.config.head_dim if "microsoft/phi" not in model_name else model.config.hidden_size // model.config.num_attention_heads,
					"num_key_value_heads":model.config.num_key_value_heads, # number key/value heads 
 
					"name_or_path":model.config._name_or_path,
					"attn_hook_names":[f'model.layers.{layer}.self_attn.o_proj' for layer in range(model.config.num_hidden_layers)],
					"layer_hook_names":[f'model.layers.{layer}' for layer in range(model.config.num_hidden_layers)],
					"prepend_bos":False}
 
	# compute indirect affect matrix
	indirect_effect = compute_indirect_mt_for_logical_reasoning(
		model, tokenizer, MODEL_CONFIG, None, data_ouput_id_folder,  
		data_prompt_path=data_prompt_path,
		_batch_size=args.bsz,
		clean_corrupt_fw_only=True
		) 
	file_data_name =  data_prompt_path.split("/")[-1]
	path_new_filter_file = f"{data_ouput_id_folder}/{file_data_name}"

	org_data = json.load(open(data_prompt_path))
	filtered_data = []
	keys_info = [e for e in list(indirect_effect.keys()) if re.match(r'run_\d+', e)]
	for idx in range(len(keys_info)):
		key_info = f'run_{idx}'
		if not is_weak_corrupted_pair(
			t_clean=indirect_effect[key_info]['target_tok_logit_in_clean'],
			c_clean=indirect_effect[key_info]['target_corrupt_tok_logit_in_clean'],
			t_corrupt=indirect_effect[key_info]['target_tok_logit_in_corrupt'],
			c_corrupt=indirect_effect[key_info]['target_corrupt_tok_logit_in_corrupt'],
		):
			filtered_data.append(org_data[idx])

	print(f"Len (filtered_data)/total_data = {len(filtered_data)}/{len(org_data)}")

	json.dump(filtered_data, open(path_new_filter_file, 'wt'), indent=1, ensure_ascii=False)

	
  
def dump_cma_cie_mt(args):

	data_output_folder = args.data_output_folder
	out_id = args.out_id #  "rule_selection_patch_prev_tok" 
	model_name = args.model_name
	data_prompt_path = args.data_prompt_path

	print(args)


	model_name_id= model_name.split('/')[-1]
	data_ouput_id_folder = f"{data_output_folder}/activation_patching_cie/patch_{model_name_id}_{out_id}/"
	os.makedirs(data_ouput_id_folder, exist_ok=True)
	json.dump(args, open(f'{data_ouput_id_folder}/run_config.json', 'wt'), default=vars, indent=1)
	print(args)

	if check_recently_modified_file(f"{data_ouput_id_folder}/run.log", second_limitation=4800):
		print(f"- Skip this {data_ouput_id_folder}, setting is running ... ")
		return 
	if os.path.exists(f"{data_ouput_id_folder}/indirect_effect.pt"):
		print(f"- Skip this {data_ouput_id_folder}, setting is done! ")
		return 
	
	config_log(data_ouput_id_folder, logging) 

	model_dtype = torch.bfloat16
	tokenizer = AutoTokenizer.from_pretrained(model_name, add_eos_token=False)
	tokenizer.pad_token= tokenizer.eos_token
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

	model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=model_dtype).to(device)
	model.eval() 

	MODEL_CONFIG={"n_heads":model.config.num_attention_heads, # number query heads 
					"n_layers":model.config.num_hidden_layers,
					"resid_dim":model.config.hidden_size,

					"head_dim": model.config.head_dim if "microsoft/phi" not in model_name else model.config.hidden_size // model.config.num_attention_heads,
					"num_key_value_heads":model.config.num_key_value_heads, # number key/value heads 

					"name_or_path":model.config._name_or_path,
					"attn_hook_names":[f'model.layers.{layer}.self_attn.o_proj' for layer in range(model.config.num_hidden_layers)],
					"layer_hook_names":[f'model.layers.{layer}' for layer in range(model.config.num_hidden_layers)],
					"prepend_bos":False}

	model_config = MODEL_CONFIG
	
	clean_activations = compute_activation_mt_for_logical_reasoning(
		model, tokenizer, MODEL_CONFIG, data_ouput_id_folder,  
		data_prompt_path=data_prompt_path,
		cached=not args.no_cached_activation,
		_batch_size=args.bsz
		)

	# compute indirect affect matrix
	indirect_effect = compute_indirect_mt_for_logical_reasoning(
		model, tokenizer, MODEL_CONFIG, clean_activations, data_ouput_id_folder,  
		data_prompt_path=data_prompt_path,
		_batch_size=args.bsz
		)
	avg_indirect_effect = indirect_effect.mean(dim=0)

	viz_heatmap_head_effect(avg_indirect_effect, 
							file_out=f"{data_ouput_id_folder}/{out_id}_indirect_affect.pdf", 
							setting_name=f"{out_id}_indirect_affect")
 
 
def combine_cie_mt(args):
 
	data_output_folder = args.data_output_folder
	out_id = args.out_id #  "rule_selection_patch_prev_tok" 
	model_name = args.model_name
	data_prompt_path = args.data_prompt_path
 
	print(args)
 
 
	model_name_id= model_name.split('/')[-1]
	data_ouput_id_folder = f"{data_output_folder}/activation_patching_cie/patch_{model_name_id}_{out_id}/"
	os.makedirs(data_ouput_id_folder, exist_ok=True)
	json.dump(args, open(f'{data_ouput_id_folder}/run_config.json', 'wt'), default=vars, indent=1)
	print(args)
 
	if check_recently_modified_file(f"{data_ouput_id_folder}/run.log", second_limitation=600):
		print(f"- Skip this {data_ouput_id_folder}, setting is running ... ")
		return 
	
	config_log(data_ouput_id_folder, logging) 


	def mapping_runs(offset, def_runs, patched_runs):
		mapping_keys = {}
		for key_run in def_runs:
			run_id = int(key_run.replace('run_', ''))
			mapping_keys[key_run] = f"run_{run_id+offset}"
		for key_run in patched_runs:
			run_id = [int(num_str) for num_str in key_run.replace('run_patched_', '')[1:-1].split(",")]
			new_run_id = tuple([run_id[0] + offset] +  run_id[1:])
			mapping_keys[key_run] = f"run_patched_{new_run_id}"
		return mapping_keys

	all_indirect_mts = []
	all_runs =  {}
	offset = 0 
	dict_info = []
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	for path_folder in args.combine_cie_mt_paths:
		all_indirect_mts.append(torch.load(f"{path_folder}/indirect_effect.pt").to(device))

		indirect_effect_logits = torch.load(f"{path_folder}/indirect_effect_logits.pt")
		all_keys = indirect_effect_logits.keys()
		def_runs = [e for e in all_keys if 'run_patched_' not in e]
		patched_runs = [e for e in all_keys if 'run_patched_' in e]
		map_combine_runs = mapping_runs(offset, def_runs, patched_runs) 

		for e in all_keys:
			all_runs[map_combine_runs[e]] = indirect_effect_logits[e]

		dict_info.append({
			'path_folder': path_folder,
			"mapping_run" : map_combine_runs
		})

		offset += len(def_runs)
		
	json.dump(dict_info, open(f'{data_ouput_id_folder}/combine_info.json', 'wt'), default=vars, indent=1)
	combine_mt =  torch.concat(all_indirect_mts, dim=0) 

	path_file_out =  f"{data_ouput_id_folder}/indirect_effect.pt"
	if  os.path.exists(path_file_out):
		path_file_out = f"{data_ouput_id_folder}/indirect_effect_v1.pt"
	torch.save(combine_mt, path_file_out)

	path_file_logits_out =  f"{data_ouput_id_folder}/indirect_effect_logits.pt"
	if  os.path.exists(path_file_logits_out):
		path_file_logits_out = f"{data_ouput_id_folder}/indirect_effect_logits_v1.pt"
	torch.save(all_runs, path_file_logits_out)
	reshape_indirect_mt_logits(path_file_logits_out)

	avg_indirect_effect = combine_mt.mean(dim=0)
	viz_heatmap_head_effect(avg_indirect_effect, 
							file_out=f"{data_ouput_id_folder}/{out_id}_indirect_affect.pdf", 
							setting_name=f"{out_id}_indirect_affect")
 
  

def dump_cma_path_patching_mt(args):

	data_output_folder = args.data_output_folder
	out_id = args.out_id #  "rule_selection_patch_prev_tok" 
	model_name = args.model_name
	data_prompt_path = args.data_prompt_path

	model_name_id= model_name.split('/')[-1]
	if args.patching_including_corrupt_prev_tok:
		data_ouput_id_folder = f"{data_output_folder}/path_patching_including_prev_tok_fixed/{model_name_id}_{out_id}/"
	else:
		data_ouput_id_folder = f"{data_output_folder}/path_patching_including_prev_tok/{model_name_id}_{out_id}/"
	os.makedirs(data_ouput_id_folder, exist_ok=True)
	json.dump(args, open(f'{data_ouput_id_folder}/run_config.json', 'wt'), default=vars, indent=1)

	if check_recently_modified_file(f"{data_ouput_id_folder}/run.log", second_limitation=1200):
		print(f"- Skip this {data_ouput_id_folder}, setting is running ... ")
		return

	config_log(data_ouput_id_folder, logging) 
	print(args)


	model_dtype = torch.bfloat16
	tokenizer = AutoTokenizer.from_pretrained(model_name, add_eos_token=False)
	tokenizer.pad_token= tokenizer.eos_token
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

	model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=model_dtype).to(device)
	model.eval() 

	MODEL_CONFIG={"n_heads":model.config.num_attention_heads, # number query heads 
					"n_layers":model.config.num_hidden_layers,
					"resid_dim":model.config.hidden_size,

					"head_dim": model.config.head_dim if "microsoft/phi" not in model_name else model.config.hidden_size // model.config.num_attention_heads,
					"num_key_value_heads":model.config.num_key_value_heads, # number key/value heads 

					"name_or_path":model.config._name_or_path,
					"attn_hook_names":[f'model.layers.{layer}.self_attn.o_proj' for layer in range(model.config.num_hidden_layers)],
					"layer_hook_names":[f'model.layers.{layer}' for layer in range(model.config.num_hidden_layers)],
					"prepend_bos":False}

	model_config = MODEL_CONFIG
	

	
	roles = args.head_roles_filter.split(",")
	if args.head_roles_by == 'prob':
		head_role_by_ap, heads_role_by_prev_tok, heads_role_by_causal_span = get_head_roles(model_name=model_name, topk=args.topk_heads, roles=roles, 
		                                                                                    patch_folder=args.patch_folder)
	elif args.head_roles_by == 'logits':
		head_role_by_ap, heads_role_by_prev_tok, heads_role_by_causal_span = get_head_roles_by_logits(model_name=model_name, topk=args.topk_heads, roles=roles,
																							patch_folder=args.patch_folder,  )

	print(len(head_role_by_ap), head_role_by_ap)

	print(head_role_by_ap)
	top_heads = [(int(e.split("-")[0]), int(e.split("-")[1])) for e in list(head_role_by_ap.keys())]

 
	top_heads.sort(key=lambda x: x[0])
	total_heads = len(top_heads)
	inspectted_pair_heads = OrderedDict({})
	for head_i_idx in range(total_heads):
		if top_heads[head_i_idx] not in inspectted_pair_heads:
			inspectted_pair_heads[top_heads[head_i_idx]] = []
		for head_j_idx in range(head_i_idx+1, total_heads):
			if top_heads[head_i_idx][0] == top_heads[head_j_idx][0]:
				continue
			inspectted_pair_heads[top_heads[head_i_idx]].append(top_heads[head_j_idx])

	clean_activations = None
	if args.frozen_itermediate_heads:
		clean_activations = compute_activation_mt_for_logical_reasoning_all_pos(
			model, tokenizer, MODEL_CONFIG, data_ouput_id_folder+"/clean/",  
			data_prompt_path=data_prompt_path, 
			prompt_type="clean",
			cached=not args.no_cached_activation
			)
		
	# compute compute_activation_mt for corrupt prompt 
	corrupt_activations = compute_activation_mt_for_logical_reasoning(
		model, tokenizer, MODEL_CONFIG, data_ouput_id_folder+"/corrupt/",  
		data_prompt_path=data_prompt_path, 
		prompt_type="corrupt",
		cached=not args.no_cached_activation
		)

		
	# compute path C, save activation with emitter heads  
	emitter_influencing_activations = compute_activation_mt_with_emitter_patched_heads(model, tokenizer, MODEL_CONFIG, corrupt_activations, 
														data_ouput_id_folder+"/emitter-corrupt-to-clean/", data_prompt_path, 
														"clean",
														inspectted_pair_heads,
														frozen_activations=clean_activations,
														args=args)

	indirect_effect = compute_path_patching_score_for_logical_reasoning(
		model, tokenizer, MODEL_CONFIG, emitter_influencing_activations, 
		data_ouput_id_folder+"/path-patching/",  
		data_prompt_path=data_prompt_path,
		patching_prompt_type="clean",
		inspectted_pair_heads=inspectted_pair_heads,
		args=args
		)
	
	all_data = [ ]
	for (idx_exp, (src_layer, src_head), (tgt_layer, tgt_head)), value in indirect_effect.items():
		all_data.append({
			'idx_exp': idx_exp,
			'src': f'{src_layer}-{src_head}',
			'tgt': f'{tgt_layer}-{tgt_head}', 
			'indirect_effect': value
		})
	df_data = pd.DataFrame(data=all_data)
	print(df_data)
	print()

	df_mean = (
		df_data.groupby(['src', 'tgt'])['indirect_effect']
		.mean()
		.reset_index()
	)

	def get_layer(x):
		return int(x.split('-')[0])

	src_order = sorted(df_mean['src'].unique(), key=get_layer)
	tgt_order = sorted(df_mean['tgt'].unique(), key=get_layer)


	heatmap_data = df_mean.pivot(index='src', columns='tgt', values='indirect_effect')
	heatmap_data = heatmap_data.reindex(index=src_order, columns=tgt_order)

	plt.figure(figsize=(10, 8))
	sns.heatmap(
		heatmap_data,
		# annot=True,       
		fmt=".4f",
		center=0,
		cmap="coolwarm",
		linewidths=0.5
	)
	
	model_name_id = model_name_id
	plt.title(f"Infor. Transformation in {model_name_id} (src -> tgt): {out_id}")
	plt.xlabel("tgt")
	plt.ylabel("src")
	plt.tight_layout()
	plt.savefig(data_ouput_id_folder+"/path-patching/indirect_effect.pdf")
	plt.show()
	# avg_indirect_effect = indirect_effect.mean(dim=0)
	
	# viz_heatmap_head_effect(avg_indirect_effect, 
	# 						file_out=f"{data_ouput_id_folder}/{out_id}_indirect_affect.pdf", 
	# 						setting_name=f"{out_id}_indirect_affect")
 


if __name__=="__main__":
					
	parser = argparse.ArgumentParser()

	parser.add_argument('--data_prompt_path', help='File path of data prompts [clean and corrupt]', type=str, required=False, default=None) 
	parser.add_argument('--out_id', help='output_id', type=str, required=True, default=None) 

	parser.add_argument('--model_name', help='model name', type=str, required=False, default="Qwen/Qwen3-8B")
	parser.add_argument('--data_output_folder', help='File path to save indirect effect to', type=str, required=False, default='./data/D_pair/symbv1/') 
	parser.add_argument('--patch_folder', help='patch_folder', type=str, required=False, default="./data/ap/symbv1/activation_patching_cie/") 
	parser.add_argument('--dump_cma_cie_mt', action="store_true", help='dump_cma_cie_mt', default=False)
	parser.add_argument('--eval_sufficient_circuit', action="store_true", help='eval_sufficient_circuit', default=False)
	parser.add_argument('--eval_necessity_circuit', action="store_true", help='eval_sufficient_circuit', default=False)
	parser.add_argument('--filter_weak_corrupted_sample', action="store_true", help='filter_weak_corrupted_sample', default=False)
	parser.add_argument('--combine_cie_mt', action="store_true", help='combine_cie_mt', default=False)
	parser.add_argument('--combine_cie_mt_paths', nargs='+', type=str) # Accepts one or more strings
	parser.add_argument('--dump_cma_path_patching_mt', action="store_true", help='dump_cma_path_patching_mt', default=False)
	parser.add_argument('--patching_including_corrupt_prev_tok', action="store_true", help='patching_including_corrupt_prev_tok', default=False)
	parser.add_argument('--detail_scan', action="store_true", help='detail_scan', default=False)
	parser.add_argument('--topk_heads', help='topk_heads', type=int, required=False, default=5) 
	parser.add_argument('--max_topk_heads', help='max_topk_heads', type=int, required=False, default=None) 
	parser.add_argument('--max_topk_heads_step', help='max_topk_heads_step', type=int, required=False, default=1) 
	parser.add_argument('--frozen_itermediate_heads', action="store_true", help='frozen_itermediate_heads', default=False)
	parser.add_argument('--head_roles_by', type=str, help='head_roles_by[logits|prob]', default='logits') 
	parser.add_argument('--head_roles_filter', type=str, help='head_roles_filter', default=None) 
	parser.add_argument('--first_circuit_eval_path', type=str, help='first_circuit_eval_path', default=None) 
	parser.add_argument('--bsz', help='bsz', type=int, default=8) 
	parser.add_argument('--no_cached_activation', action="store_true", help='no_cached_activation', default=False)

	args = parser.parse_args()

	# -----------------------
	if args.eval_sufficient_circuit or args.eval_necessity_circuit:
		eval_circuit(args) 
	
	if args.filter_weak_corrupted_sample:
		filter_weak_corrupted_sample(args)

	if args.dump_cma_cie_mt:
		dump_cma_cie_mt(args)

	if args.dump_cma_path_patching_mt:
		dump_cma_path_patching_mt(args)


	if args.combine_cie_mt:
		combine_cie_mt(args)