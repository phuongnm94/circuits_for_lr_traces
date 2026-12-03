import pickle
import random 
import torch 
from tqdm import tqdm
from baukit import TraceDict, get_module
import bitsandbytes as bnb
import gc, numpy as np
from transformers.generation.stopping_criteria import StoppingCriteria
from transformers import AutoConfig
import re
from collections import OrderedDict
import matplotlib.pyplot as plt  
import seaborn as sns  
import torch.nn.functional as F
import logging, sys
import time 
import copy, math 
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np, os
import glob, torch, pandas as pd, json 
import seaborn as sns 
from pprint import pprint



def check_recently_modified_file(file_path, second_limitation=1800):
    if os.path.exists(file_path):
        # Get modification time and current time
        mtime = os.path.getmtime(file_path)
        current_time = time.time()
        
        # 30 minutes * 60 seconds = 1800 seconds
        if (current_time - mtime) <= second_limitation:
            return True
    return False

class PrintToLogger:
    def write(self, message):
        message = message.strip()
        if message:
            logging.info(message)

    def flush(self):
        pass

def config_log(output_dir, logging):
	# -----------------------
	# config logging
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s [%(levelname)s] %(message)s",
		handlers=[
			logging.FileHandler(f"{output_dir}/run.log", encoding="utf-8"),
			logging.StreamHandler(sys.stdout)
		]
	)
	sys.stdout = PrintToLogger()
	# sys.stderr = PrintToLogger()
	print(output_dir)
	pass

def mapping_offset_to_idx2(start_offset_, end_offset_, tokenizer_offsets):
	start_tok_idx = None
	end_tok_idx = None
	for tok_idx, (s, e) in enumerate(tokenizer_offsets):
		if start_tok_idx is None and s<= start_offset_ < e:
			start_tok_idx = tok_idx
		if  end_tok_idx is None and  s< end_offset_ <= e:
			end_tok_idx = tok_idx+1
	return [start_tok_idx, end_tok_idx]
 
def viz_heatmap_head_effect(synonym_indirect_effect, file_out, setting_name):
	img = sns.heatmap(synonym_indirect_effect.cpu(),  
					   square=True,
					   xticklabels='auto', 
					   yticklabels='auto', cmap="RdBu", center=-0.002)
	plt.title(setting_name)
	plt.xlabel("Head index")
	plt.ylabel("Layer index")
	plt.savefig(f"{file_out}")
	# plt.show()
	plt.clf()

def viz_heatmap_head_effectV2(synonym_indirect_effect, folder_data, setting_name, center=None, cells_to_highlight=[]):
	plt.figure(figsize=(10, 6))
	img = sns.heatmap(synonym_indirect_effect,  
                   square=True,
					xticklabels='auto', 
					yticklabels='auto',
					cmap="RdBu", # cmap="RdBu",  seismic
					center= center if center is not None else -0.002)
      

	for row, col, angle, color, _ in cells_to_highlight:
		img.add_patch(Rectangle((col, row), angle*1, angle*1, fill=False, edgecolor=color, lw=1 ))
    
	lg = set([(angle,color, role) for _,_,angle,color, role in cells_to_highlight])
	img.legend(handles=[plt.Line2D([0],[0], color=color, lw=2, label=role) for angle,color, role in lg],  bbox_to_anchor=(1.25, 1), loc='upper left')
            
	plt.title(setting_name)
	plt.xlabel("Head index")
	plt.ylabel("Layer index")
	plt.tight_layout(pad=5)
	plt.savefig(f"{folder_data}/{setting_name}.png")
	plt.savefig(f"{folder_data}/{setting_name}.pdf")
	plt.show()

def get_topk(matrix_tensor, top_k, largest=True):
	# To find global top k indices, you can flatten the tensor
	H, W = matrix_tensor.shape
	flat_tensor = matrix_tensor.view(-1)

	# Get top k values and flattened indices
	values, indices_flat = torch.topk(flat_tensor, top_k, largest=largest)

	# Convert flattened indices to 2D indices
	indices_2d = torch.cat(((indices_flat // W).unsqueeze(1), (indices_flat % W).unsqueeze(1)), dim=1)

	return list(zip(values.cpu().tolist(), indices_2d.numpy().tolist()))

def split_activations_by_head(activations, MODEL_CONFIG):
	# new_shape = activations.size()[:-1] + (MODEL_CONFIG['n_heads'], MODEL_CONFIG['resid_dim']//MODEL_CONFIG['n_heads']) # split by head: + (n_attn_heads, hidden_size/n_attn_heads)
	if MODEL_CONFIG['n_heads'] !=  MODEL_CONFIG['num_key_value_heads']:
		new_shape = activations.size()[:-1] + (MODEL_CONFIG['n_heads'],  MODEL_CONFIG['head_dim']) 
	else:
		new_shape = activations.size()[:-1] + (MODEL_CONFIG['n_heads'],  MODEL_CONFIG['resid_dim']//MODEL_CONFIG['n_heads']) # split by head: + (n_attn_heads, hidden_size/n_attn_heads)
	
	activations = activations.view(*new_shape)  # (batch_size, n_tokens, n_heads, head_hidden_dim)
	return activations

def decode_to_vocab(prob_dist, tokenizer, k=5) -> list:
	"""
	Decodes and returns the top K words of a probability distribution

	Parameters:
	prob_dist: torch tensor of model logits (distribution over the vocabulary)
	tokenizer: huggingface model tokenizer
	k: number of vocabulary words to include

	Returns:
	list of top K decoded vocabulary words in the probability distribution as strings, along with their probabilities (float)
	"""
	get_topk = lambda  x,K=1: torch.topk(torch.softmax(x, dim=-1), dim=-1, k=K)
	if not isinstance(prob_dist, torch.Tensor):
		prob_dist = torch.Tensor(prob_dist)

	return [(tokenizer.decode(x),round(y.item(), 5)) for x,y in zip(get_topk(prob_dist,k).indices[0],get_topk(prob_dist,k).values[0])]

def decode_to_vocab_v2(prob_dist, tokenizer, k=5) -> list:
	"""
	Decodes and returns the top K words of a probability distribution

	Parameters:
	prob_dist: torch tensor of model logits (distribution over the vocabulary)
	tokenizer: huggingface model tokenizer
	k: number of vocabulary words to include

	Returns:
	list of top K decoded vocabulary words in the probability distribution as strings, along with their probabilities (float)
	"""
	get_topk = lambda  x,K=1: torch.topk(torch.softmax(x, dim=-1), dim=-1, k=K)
	if not isinstance(prob_dist, torch.Tensor):
		prob_dist = torch.Tensor(prob_dist)

	# return [(int(x.item()), tokenizer.decode(x),round(y.item(), 5)) for x,y in zip(get_topk(prob_dist,k).indices[0],get_topk(prob_dist,k).values[0])]
	return [(int(x.item()), round(y.item(), 5)) for x,y in zip(get_topk(prob_dist,k).indices[0],get_topk(prob_dist,k).values[0])]

def replace_activation_w_avg(layer_head_token_pairs, activations, model, model_config, idx_map, batched_input=False, last_token_only=False):
	"""
	An intervention function for replacing activations with a computed average value.
	This function replaces the output of one (or several) attention head(s) with a pre-computed average value 
	(usually taken from another set of runs with a particular property).
	The batched_input flag is used for systematic interventions where we are sweeping over all attention heads for a given (layer,token)
	The last_token_only flag is used for interventions where we only intervene on the last token (such as zero-shot or concept-naming)

	Parameters:
	layer_head_token_pairs: list of tuple triplets each containing a layer index, head index, and token index [(L,H,T), ...]
	activations: torch tensor of the   activations (across ICL prompts) for each attention head of the model.
	model: huggingface model
	model_config: contains model config information (n layers, n heads, etc.)
	idx_map: dict mapping prompt label indices to ground truth label indices
	batched_input: whether or not to batch the intervention across all heads
	last_token_only: whether our intervention is only at the last token

	Returns: 
	rep_act: A function that specifies how to replace activations with an average when given a hooked pytorch module.
	"""
	if not batched_input:
		edit_layers = set([x[0] for x in layer_head_token_pairs])
	else:
		edit_layers = set()
		for layer_head in layer_head_token_pairs:
			edit_layers = set([x[0] for x in layer_head]).union(edit_layers)



	def rep_act(output, layer_name, inputs):
		current_layer = int(layer_name.split('.')[2])
		if current_layer in edit_layers:	
			if isinstance(inputs, tuple):
				inputs = inputs[0]
			
			# Determine shapes for intervention
			original_shape = inputs.shape
			new_shape = inputs.size()[:-1] + (model_config['n_heads'], model_config['head_dim']) # split by head: + (n_attn_heads, hidden_size/n_attn_heads)
			inputs = inputs.view(*new_shape) # inputs shape: (batch_size , tokens (n), heads, hidden_dim)
			
			# Perform Intervention:
			if batched_input:
			# Patch activations from avg activations into baseline sentences (i.e. n_head baseline sentences being modified in this case)
				for i_batch, _ in enumerate(idx_map):
					for (layer, head_n, token_n) in layer_head_token_pairs[i_batch]:
						if layer == current_layer:
							inputs[i_batch, token_n, head_n] = activations[i_batch][layer, head_n, idx_map[i_batch][token_n]]
			elif last_token_only:
			# Patch activations only at the last token for interventions like
				for (layer,head_n,token_n) in layer_head_token_pairs:
					if layer == current_layer:
						inputs[-1,-1,head_n] = activations[layer,head_n,idx_map[token_n]]
			else:
			# Patch activations into baseline sentence found at index, -1 of the batch (targeted & multi-token patching)
				for (layer, head_n, token_n) in layer_head_token_pairs:
					if layer == current_layer:
						inputs[-1, token_n, head_n] = activations[layer,head_n,idx_map[token_n]]
			
			inputs = inputs.view(*original_shape)
			proj_module = get_module(model, layer_name)
			out_proj = proj_module.weight

			if 'gpt2-xl' in model_config['name_or_path']: # GPT2-XL uses Conv1D (not nn.Linear) & has a bias term, GPTJ does not
				out_proj_bias = proj_module.bias
				new_output = torch.addmm(out_proj_bias, inputs.squeeze(), out_proj)
				
			elif 'gpt-j' in model_config['name_or_path'] or 'gemma' in model_config['name_or_path']:
				new_output = torch.matmul(inputs, out_proj.T)

			elif 'gpt-neox' in model_config['name_or_path'] or 'pythia' in model_config['name_or_path']:
				out_proj_bias = proj_module.bias
				new_output = torch.addmm(out_proj_bias, inputs.squeeze(), out_proj.T)
			
			elif 'llama' in model_config['name_or_path']:
				if '70b' in model_config['name_or_path']:
					# need to dequantize weights
					out_proj_dequant = bnb.functional.dequantize_4bit(out_proj.data, out_proj.quant_state)
					new_output = torch.matmul(inputs, out_proj_dequant.T)
				else:
					new_output = torch.matmul(inputs, out_proj.T)
			
			elif 'olmo' in model_config['name_or_path'].lower():
				new_output = torch.matmul(inputs, out_proj.T)
			elif 'qwen' in model_config['name_or_path'].lower() or 'phi' in model_config['name_or_path'].lower():
				new_output = torch.matmul(inputs, out_proj.T)


			return new_output
		else:
			return output

	return rep_act
  
def replace_activation_w_two_activations(layer_head_token_pairs, activations, frozen_activations,  model, model_config, idx_map, batched_input=False, last_token_only=False):
	"""
	An intervention function for replacing activations with a computed average value.
	This function replaces the output of one (or several) attention head(s) with a pre-computed average value 
	(usually taken from another set of runs with a particular property).
	The batched_input flag is used for systematic interventions where we are sweeping over all attention heads for a given (layer,token)
	The last_token_only flag is used for interventions where we only intervene on the last token (such as zero-shot or concept-naming)

	Parameters:
	layer_head_token_pairs: list of tuple triplets each containing a layer index, head index, and token index [(L,H,T), ...]
	activations: torch tensor of the   activations (across ICL prompts) for each attention head of the model.
	model: huggingface model
	model_config: contains model config information (n layers, n heads, etc.)
	idx_map: dict mapping prompt label indices to ground truth label indices
	batched_input: whether or not to batch the intervention across all heads
	last_token_only: whether our intervention is only at the last token

	Returns: 
	rep_act: A function that specifies how to replace activations with an average when given a hooked pytorch module.
	"""
	if not batched_input:
		edit_layers = set([x[0] for x in layer_head_token_pairs])
	else:
		edit_layers = set()
		for layer_head in layer_head_token_pairs:
			edit_layers = set([x[0] for x in layer_head]).union(edit_layers)



	def rep_act(output, layer_name, inputs):
		current_layer = int(layer_name.split('.')[2])
		new_output = output

		# if current_layer in edit_layers:	
		if isinstance(inputs, tuple):
			inputs = inputs[0]

		
		# Determine shapes for intervention
		original_shape = inputs.shape
		new_shape = inputs.size()[:-1] + (model_config['n_heads'], model_config['head_dim']) # split by head: + (n_attn_heads, hidden_size/n_attn_heads)
		inputs = inputs.view(*new_shape) # inputs shape: (batch_size , tokens (n), heads, hidden_dim)
		
		# Perform Intervention:
		if batched_input:
		# Patch activations from avg activations into baseline sentences (i.e. n_head baseline sentences being modified in this case)
			inputs = inputs.clone()
			for i_batch, _ in enumerate(idx_map):
				for (layer, head_n, token_n) in layer_head_token_pairs[i_batch]:
					if layer == current_layer:
						inputs[i_batch, token_n, head_n] = activations[i_batch][layer, head_n, idx_map[i_batch][token_n]]
					
			if current_layer not in edit_layers:
				# process frozen layer 
				inputs[i_batch, :, :] = frozen_activations[i_batch][current_layer].view(-1, model_config['n_heads'], model_config['head_dim']) 

		elif last_token_only:
		# Patch activations only at the last token for interventions like
			for (layer,head_n,token_n) in layer_head_token_pairs:
				if layer == current_layer:
					inputs[-1,-1,head_n] = activations[layer,head_n,idx_map[token_n]]
		else:
		# Patch activations into baseline sentence found at index, -1 of the batch (targeted & multi-token patching)
			for (layer, head_n, token_n) in layer_head_token_pairs:
				if layer == current_layer:
					inputs[-1, token_n, head_n] = activations[layer,head_n,idx_map[token_n]]
		
		inputs = inputs.view(*original_shape)
		proj_module = get_module(model, layer_name)
		out_proj = proj_module.weight

		if 'gpt2-xl' in model_config['name_or_path']: # GPT2-XL uses Conv1D (not nn.Linear) & has a bias term, GPTJ does not
			out_proj_bias = proj_module.bias
			new_output = torch.addmm(out_proj_bias, inputs.squeeze(), out_proj)
			
		elif 'gpt-j' in model_config['name_or_path'] or 'gemma' in model_config['name_or_path']:
			new_output = torch.matmul(inputs, out_proj.T)

		elif 'gpt-neox' in model_config['name_or_path'] or 'pythia' in model_config['name_or_path']:
			out_proj_bias = proj_module.bias
			new_output = torch.addmm(out_proj_bias, inputs.squeeze(), out_proj.T)
		
		elif 'llama' in model_config['name_or_path']:
			if '70b' in model_config['name_or_path']:
				# need to dequantize weights
				out_proj_dequant = bnb.functional.dequantize_4bit(out_proj.data, out_proj.quant_state)
				new_output = torch.matmul(inputs, out_proj_dequant.T)
			else:
				new_output = torch.matmul(inputs, out_proj.T)
		
		elif 'olmo' in model_config['name_or_path'].lower():
			new_output = torch.matmul(inputs, out_proj.T)
		elif 'qwen' in model_config['name_or_path'].lower() or 'phi' in model_config['name_or_path'].lower():
			new_output = torch.matmul(inputs, out_proj.T)


		return new_output
		# else:
		# return output

	return rep_act
  
def mapping_name(official_name):
	mapping_dict = {
		# 'premise_selection': 'source_infer_token',
		# 'premise_sel.term.': 'go_next_source_infer_token',
		# 'premise_selection_termination_reverse': 'go_next_source_infer_token',
		# 'rule_selection':'rule_id',
		# 'traversal_alg': 'traversal_alg',
		# 'traversal_alg': 'traversal_alg',
		# 'fact_derivation': 'fact_derivation',
		# 'premise_in_kb': 'fact_in_kb',
		# 'premise_in_kb': 'go_next_fact_in_kb',
		# 'fact_derivation': 'target_infer_token',
		# 'syntax': 'syntax_token',
	}
	# reverse_mapping = dict([(v, k) for k, v in mapping_dict.items() if "reverse" not in k])
	# if official_name not in mapping_dict and official_name in reverse_mapping:
	# 	return reverse_mapping.get(official_name)

	return mapping_dict.get(official_name, official_name)

def mapping_to_official_role_name(name, add_denotation=False):
	official_name = {"Act.Patch. Causal rule_selection": "Read Rule Content"+(" (RC)" if add_denotation else ""),
			"Act.Patch. Causal rule_selection_id1num": "Read Rule Content"+(" (RC)" if add_denotation else ""),
			"rule_selection": "Read Rule Content"+(" (RC)" if add_denotation else ""),
			"rule_selection_id1num": "Read Rule Content"+(" (RC)" if add_denotation else ""),
			"rs_caused_by_ps": "Read Selected Premise"+(" (SP)" if add_denotation else ""),

			"Act.Patch. Causal rs_caused_by_ps": "Read Selected Premise"+(" (SP)" if add_denotation else ""),
			# 
			"Act.Patch. Causal premise_selection_termination": "Read Rule Condition",
			"premise_selection_termination": "Read Rule Condition",
			# 
			"Act.Patch. Causal premise_selection": "Read Fact",
			"premise_selection": "Read Fact",
			# 
			"Act.Patch. Causal traversal_alg": "Read Traversal Alg. Few-shots",
			"traversal_alg": "Read Traversal Alg. Few-shots",
			# 
			"Act.Patch. premise_selection_termination": "Match Rule Condition",
			"previous_tok_premise_selection_termination": "Match Rule Condition",
			# 
			"Act.Patch. traversal_alg": "Favor Traversal Alg.",
			"previous_tok_traversal_alg": "Favor Traversal Alg.",
			# 
			"Act.Patch. rule_selection": "Select Rule Triggered by RC",
			"previous_tok_rule_selection": "Select Rule Triggered by RC",
			"Act.Patch. rule_selection_id1num": "Select Rule Triggered by RC",
			"previous_tok_rule_selection_id1num": "Select Rule Triggered by RC",
			"previous_tok_rs_caused_by_ps": "Select Rule Triggered by SP",
			"Act.Patch. rs_caused_by_ps": "Select Rule Triggered by SP",
			# 
			"Act.Patch. premise_selection": "Select Premise",
			"previous_tok_premise_selection": "Select Premise",
			}.get(name, name)
	return official_name

def get_head_roles(*arg, **kwargs):
	if 'patch_folder' not in kwargs:
		kwargs['patch_folder'] = "./data/ap/symbv1/activation_patching_cie/"
	return _get_head_roles(*arg, **kwargs, 
						get_indirect_mt_func=get_indirect_mt, file_name_pattern='indirect_effect.pt')

def get_head_roles_by_logits(*arg, **kwargs):
	if 'patch_folder' not in kwargs:
		kwargs['patch_folder'] = "./data/ap/symbv1/activation_patching_cie/"
	return _get_head_roles(*arg, **kwargs, 
						get_indirect_mt_func=get_indirect_mt_logits, 
						file_name_pattern='indirect_effect_logits.pt',
						get_indirect_mt_func_kwargs={
							# 'noise_threshold': 0.5,
							'key_check': 'logit'
						})
	
def _get_head_roles(model_name,  topk=5, patch_folder="./data/D_pair/symbv1/", 
				   roles=[ "traversal_alg", 'premise_selection', 'premise_selection_termination',  'rule_selection'], # ,   "fact_derivation" 
				   get_indirect_mt_func=None,
				   get_indirect_mt_func_kwargs={},
				   file_name_pattern='indirect_effect.pt'):
	total_heads = []
	total_heads_role_by_prev_tok = []
	total_heads_role_by_causal_span = []
	
	model_id = model_name.split("/")[-1]

	for corrupt_id in roles:
		indirect_path2 = f'{patch_folder}/patch_{model_id}_{corrupt_id}/{file_name_pattern}'
		if os.path.exists(indirect_path2):
			_, _, top_heads_causal = get_indirect_mt_func(indirect_path2, topk=topk, **get_indirect_mt_func_kwargs)
		else:
			top_heads_causal = []

		# indirect_path = f'{patch_folder}/patch_{model_id}_{corrupt_id}_patch_prev_tok/{file_name_pattern}' \
		# 	if os.path.exists(f'{patch_folder}/patch_{model_id}_{corrupt_id}_patch_prev_tok/{file_name_pattern}') \
		# 		else f'{patch_folder}/patch_{model_id}_previous_tok_{corrupt_id}/{file_name_pattern}'
		
		indirect_path =  f'{patch_folder}/patch_{model_id}_previous_tok_{corrupt_id}/{file_name_pattern}'
		if os.path.exists(indirect_path):
			_, _, top_heads = get_indirect_mt_func(indirect_path, topk=topk) 
		else:
			top_heads = []


		# indirect_folder = "/".join(indirect_path.split("/")[:-1])
		total_heads_role_by_prev_tok += [(e[1][0], e[1][1], corrupt_id) for e in top_heads]
		total_heads_role_by_causal_span += [(e[1][0], e[1][1], corrupt_id) for e in top_heads_causal] 
		total_heads += total_heads_role_by_prev_tok + total_heads_role_by_causal_span
	
	def combine_role_by_heads(__head_roles):
		head_role_by_ap = OrderedDict({})
		for e in __head_roles:
			if f"{e[0]}-{e[1]}" not in head_role_by_ap:
				head_role_by_ap[f"{e[0]}-{e[1]}"] = []
			official_name = e[-1].split(" ")[-1]
			if mapping_name(official_name) is not None and mapping_name(official_name) not in head_role_by_ap[f"{e[0]}-{e[1]}"]:
				head_role_by_ap[f"{e[0]}-{e[1]}"].append(mapping_name(official_name))
		for e in __head_roles:
			if head_role_by_ap[f"{e[0]}-{e[1]}"] == []:
				head_role_by_ap.pop(f"{e[0]}-{e[1]}")
		return head_role_by_ap
	
	# print(total_heads_role_by_prev_tok)
	# print(total_heads_role_by_causal_span)
	heads_role_by_prev_tok = combine_role_by_heads(total_heads_role_by_prev_tok )  
	heads_role_by_causal_span = combine_role_by_heads(total_heads_role_by_causal_span)
	head_role_by_ap = combine_role_by_heads(total_heads_role_by_prev_tok+total_heads_role_by_causal_span)

	return head_role_by_ap,  heads_role_by_prev_tok,  heads_role_by_causal_span


 
def is_valid_number(val):
	# 1. Ensure the value is not None
	# 2. Guard against non-numeric types (e.g., strings) if necessary
	# 3. Check that it is a finite number (not NaN, inf, or -inf)
	val = val.item() if isinstance(val, torch.Tensor) else val
	return val is not None and isinstance(val, (int, float)) and math.isfinite(val)

# def compute_rate_of_logit_diff_score(i_sample, log_data_stats, edge_check, key_infor='logit'):

# 	if not isinstance(edge_check, tuple):
# 		return None 
# 	(idx_exp, (src_layer, src_head), (tgt_layer, tgt_head)) = edge_check
# 	if is_valid_number(log_data_stats[edge_check]):
# 		return log_data_stats[edge_check]

# 	corrupt_tok_in_clean = log_data_stats[f'run_{i_sample}'][f'target_corrupt_tok_{key_infor}_in_clean']   
# 	corrupt_tok_in_corrupt = log_data_stats[f'run_{i_sample}'][f'target_corrupt_tok_{key_infor}_in_corrupt']  
# 	corrupt_tok_in_patched = log_data_stats[edge_check][f'target_corrupt_tok_{key_infor}_in_patched']   

# 	target_tok_in_clean = log_data_stats[f'run_{i_sample}'][f'target_tok_{key_infor}_in_clean'] 
# 	target_tok_in_corrupt = log_data_stats[f'run_{i_sample}'][f'target_tok_{key_infor}_in_corrupt']  
# 	target_tok_in_patched = log_data_stats[edge_check][f'target_tok_{key_infor}_in_patched']   

# 	delta_t_patched = target_tok_in_patched-corrupt_tok_in_patched
# 	delta_t_clean = target_tok_in_clean-corrupt_tok_in_clean
# 	delta_t_corrupt = target_tok_in_corrupt-corrupt_tok_in_corrupt

# 	ranking_score = (delta_t_clean-delta_t_patched) / (delta_t_clean-delta_t_corrupt)   \
# 		if (log_data_stats[f'run_{idx_exp}']['target_tok_prob_in_clean'] - log_data_stats[f'run_{idx_exp}']['target_tok_prob_in_corrupt'] ) >= 0.02 else None
# 		# if abs(delta_t_clean-delta_t_corrupt) >=0.02 else None
# 	return ranking_score.item() if  isinstance(ranking_score, torch.Tensor) else ranking_score

def compute_rate_of_logit_diff_score(i_sample, log_data_stats, edge_check, key_infor='logit'):

	if not isinstance(edge_check, tuple):
		return None 
	(idx_exp, (src_layer, src_head), (tgt_layer, tgt_head)) = edge_check
	if is_valid_number(log_data_stats[edge_check]):
		return log_data_stats[edge_check]

	corrupt_tok_in_clean = log_data_stats[f'run_{i_sample}'][f'target_corrupt_tok_{key_infor}_in_clean']   
	corrupt_tok_in_corrupt = log_data_stats[f'run_{i_sample}'][f'target_corrupt_tok_{key_infor}_in_corrupt']  
	corrupt_tok_in_patched = log_data_stats[edge_check][f'target_corrupt_tok_{key_infor}_in_patched']   

	target_tok_in_clean = log_data_stats[f'run_{i_sample}'][f'target_tok_{key_infor}_in_clean'] 
	target_tok_in_corrupt = log_data_stats[f'run_{i_sample}'][f'target_tok_{key_infor}_in_corrupt']  
	target_tok_in_patched = log_data_stats[edge_check][f'target_tok_{key_infor}_in_patched']   

	delta_t_patched = target_tok_in_patched-corrupt_tok_in_patched
	delta_t_clean = target_tok_in_clean-corrupt_tok_in_clean
	delta_t_corrupt = target_tok_in_corrupt-corrupt_tok_in_corrupt

	ranking_score = (delta_t_clean-delta_t_patched) / (delta_t_clean-delta_t_corrupt)   \
		if not is_weak_corrupted_pair(target_tok_in_corrupt, target_tok_in_clean, corrupt_tok_in_corrupt, corrupt_tok_in_clean) else None 
		#	 (log_data_stats[f'run_{idx_exp}']['target_tok_prob_in_clean'] - log_data_stats[f'run_{idx_exp}']['target_tok_prob_in_corrupt'] ) >= 0.02 else None
		# if abs(delta_t_clean-delta_t_corrupt) >=0.02 else None
	return ranking_score.item() if  isinstance(ranking_score, torch.Tensor) else ranking_score

def compute_prob_diff_score(i_sample, log_data_stats, edge_check):
	key_infor='prob'

	if not isinstance(edge_check, tuple):
		return None 
	(idx_exp, (src_layer, src_head), (tgt_layer, tgt_head)) = edge_check
	if is_valid_number(log_data_stats[edge_check]):
		return log_data_stats[edge_check]

	corrupt_tok_in_clean = log_data_stats[f'run_{i_sample}'][f'target_corrupt_tok_{key_infor}_in_clean']   
	corrupt_tok_in_corrupt = log_data_stats[f'run_{i_sample}'][f'target_corrupt_tok_{key_infor}_in_corrupt']  
	corrupt_tok_in_patched = log_data_stats[edge_check][f'target_corrupt_tok_{key_infor}_in_patched']   

	target_tok_in_clean = log_data_stats[f'run_{i_sample}'][f'target_tok_{key_infor}_in_clean'] 
	target_tok_in_corrupt = log_data_stats[f'run_{i_sample}'][f'target_tok_{key_infor}_in_corrupt']  
	target_tok_in_patched = log_data_stats[edge_check][f'target_tok_{key_infor}_in_patched']   

	ranking_score = target_tok_in_clean - target_tok_in_patched  \
		if target_tok_in_clean - target_tok_in_corrupt >= 0.02 else None
	return ranking_score.item() if  isinstance(ranking_score, torch.Tensor) else ranking_score


def compute_rate_of_logit_diff_path_score_by_tensor(indirect_path, key_check='logit'):
	org_indirect_effect = torch.load(open(indirect_path.replace(".pt", "")+"_tensor.pt", "rb")) 
	corrupt_tok_in_clean = org_indirect_effect[f'target_corrupt_tok_{key_check}_in_clean']   
	corrupt_tok_in_corrupt = org_indirect_effect[f'target_corrupt_tok_{key_check}_in_corrupt']  
	corrupt_tok_in_patched = org_indirect_effect[f'target_corrupt_tok_{key_check}_in_patched']   

	target_tok_in_clean = org_indirect_effect[f'target_tok_{key_check}_in_clean'] 
	target_tok_in_corrupt = org_indirect_effect[f'target_tok_{key_check}_in_corrupt']  
	target_tok_in_patched = org_indirect_effect[f'target_tok_{key_check}_in_patched']   

	delta_t_patched = target_tok_in_patched-corrupt_tok_in_patched
	delta_t_clean = target_tok_in_clean-corrupt_tok_in_clean
	delta_t_corrupt = target_tok_in_corrupt-corrupt_tok_in_corrupt

	mask = ~(is_weak_corrupted_pair(target_tok_in_corrupt, target_tok_in_clean, corrupt_tok_in_corrupt, corrupt_tok_in_clean)).squeeze()
	check_ranking_scores = (	
		(delta_t_clean -  delta_t_patched)  / (delta_t_clean - delta_t_corrupt)
	) [mask]
	
	# check_ranking_scores = ((	
	# 	(delta_t_clean-delta_t_patched) / (delta_t_clean-delta_t_corrupt)   
	# ) ) 
 
	return check_ranking_scores, org_indirect_effect['head_pairs']

def get_circuit(all_path_files, strong_flow_threshold, score_by_logit_diff=True, load_cached_tensor=True):
	information_flow_score = {}
	all_path_files.sort()
	for path_check in all_path_files:
		if not os.path.exists(path_check.replace(".pt", "")+"_tensor.pt" ) or not score_by_logit_diff:
			# reshape indirect path mt logits
			if load_cached_tensor:
				reshape_indirect_path_mt_logits(path_check)

			all_stats = torch.load(path_check)
			all_data = [ ]

			for kk, value in all_stats.items():
				if not isinstance(kk, tuple):
					continue 
				(idx_exp, (src_layer, src_head), (tgt_layer, tgt_head)) = kk
				if score_by_logit_diff:
					indirect_effect = compute_rate_of_logit_diff_score(idx_exp, all_stats, kk, key_infor='logit')
				else:
					indirect_effect = compute_prob_diff_score(idx_exp, all_stats, kk)


				all_data.append({
					'idx_exp': idx_exp,
					'src': f'{src_layer}-{src_head}',
					'tgt': f'{tgt_layer}-{tgt_head}',    
					'indirect_effect': indirect_effect
				})
		else:
			# scand data tensor - indirect path mt logits
			path_ranking_scores, head_pairs = compute_rate_of_logit_diff_path_score_by_tensor(path_check, key_check='logit')
			all_data = [ ]
			for idx_exp in range(path_ranking_scores.shape[0]):
				for idx_pair, ((src_layer, src_head), (tgt_layer, tgt_head)) in enumerate(head_pairs):
					all_data.append({
						'idx_exp': idx_exp,
						'src': f'{src_layer}-{src_head}',
						'tgt': f'{tgt_layer}-{tgt_head}',    
						'indirect_effect': path_ranking_scores[idx_exp, idx_pair].item() \
							  if isinstance(path_ranking_scores[idx_exp, idx_pair], torch.Tensor) else \
								path_ranking_scores[idx_exp, idx_pair]
					})

		df_data = pd.DataFrame(data=all_data)
		# print(df_data)

		
		path_check_config = "/".join(path_check.split("/")[:-2])+"/run_config.json"
		information_type = json.load(open(f'{path_check_config}'))["out_id"]

		def f_filter(values): 
			return np.mean([e for e in values if is_valid_number(e)])

		df_mean = (
			df_data.groupby(['src', 'tgt'])['indirect_effect']
			.aggregate(f_filter)
			.reset_index()
		)


		def get_layer(x):
			return int(x.split('-')[0])

		src_order = sorted(df_mean['src'].unique(), key=get_layer)
		tgt_order = sorted(df_mean['tgt'].unique(), key=get_layer)

		heatmap_data = df_mean.pivot(index='src', columns='tgt', values='indirect_effect')
		heatmap_data = heatmap_data.reindex(index=src_order, columns=tgt_order)
		
		mapping_flow = {
			row: (
				heatmap_data.loc[row][heatmap_data.loc[row] > strong_flow_threshold]
				# .nlargest(topk)
				.to_dict()
			)
			for row in heatmap_data.index
		}
		mapping_flow = dict([(k,v) for k, v in mapping_flow.items() if len(v) >0])
		def mapping_name(n):
			return {
				# "traversal_alg": "traversal_alg"
			}.get(n, n)
		
		if mapping_name(information_type) in information_flow_score:
			for source_head in list(information_flow_score[mapping_name(information_type)].keys()) + list(mapping_flow.keys()):
				if source_head not in information_flow_score[mapping_name(information_type)]:
					information_flow_score[mapping_name(information_type)][source_head] = {}
				information_flow_score[mapping_name(information_type)][source_head].update(mapping_flow.get(source_head, {}))
		else:
			information_flow_score[mapping_name(information_type)] = mapping_flow

	return information_flow_score
 
def do_intervention(args, model, global_signals=None):
	"""_summary_

	Args:
		args (_type_): args params:
		- model_name
		- intervention \in {disable_head, disable_multi_heads}
			- require head_roles if disable_multi_heads or provided [head_indexes] is list 
		- disable_head_idx layer-headidx 

		model (_type_): llm

	Returns:
		list: hook_handles
		- for removing: 
			hook_handle.remove()
	"""
	hook_handles = []
 
	def do_intervene_head(disable_head_idx, roles=None, weight=0.1):
		print(f"Do intervene head: weight={weight}, {disable_head_idx}, role={roles}")
		dis_info = disable_head_idx.split("-")
		if "microsoft/phi" in args.model_name:
			head_dim = model.config.hidden_size // model.config.num_attention_heads
		else:
			head_dim = model.config.head_dim

		layer, head_idx = int(dis_info[0]), int(dis_info[1])
		roles = set(roles) if roles is not None else set()

		# Access Activations 
		def hook_fn(module, input): 
			def check_condition(_sample_idx):
				if global_signals['applying_intervention_with_role'][_sample_idx] is None:
					return False 
				
				check_set = set(global_signals['applying_intervention_with_role'][_sample_idx].split("|"))
				if len(check_set.intersection(roles)) > 0:
					return True
				else:
					return False
				
			if isinstance(input, tuple): 
				if global_signals is None:
					input[0][:, :, head_idx*head_dim: (head_idx+1)*head_dim] = weight * input[0][:, :, head_idx*head_dim: (head_idx+1)*head_dim]
					return input 
				else:
					batch_size = input[0].shape[0] 
					for sample_idx in range(batch_size):
						if check_condition(sample_idx):
							input[0][sample_idx, -1, head_idx*head_dim: (head_idx+1)*head_dim] = weight * input[0][sample_idx, -1, head_idx*head_dim: (head_idx+1)*head_dim]
					return input
			else:
				if global_signals is None:
					input[:, :, head_idx*head_dim: (head_idx+1)*head_dim] = weight * input[:, :, head_idx*head_dim: (head_idx+1)*head_dim]
					return input
				else:
					batch_size = input.shape[0] 
					for sample_idx in range(batch_size):
						if check_condition(sample_idx):
							input[sample_idx, -1, head_idx*head_dim: (head_idx+1)*head_dim] =  weight*input[sample_idx, -1, head_idx*head_dim: (head_idx+1)*head_dim]
					return input
				 
				
		md = model.get_submodule(f'model.layers.{layer}.self_attn.o_proj')
		hook_handle = md.register_forward_pre_hook(hook_fn)
		hook_handles.append(hook_handle)


	def do_intervene_head_by_accumulating(emitter_head, reciever_head, roles, weight=0.1):
		print(f"Do intervene head: weight={weight}, {emitter_head}, role={roles}")
		print(f"Do intervene head: weight={weight}, {reciever_head}, role={roles}")
		def get_head_idx(head_name):
			dis_info = head_name.split("-")
			_layer, _head_idx = int(dis_info[0]), int(dis_info[1])
			return _layer, _head_idx
		
		rec_layer, rec_head = get_head_idx(reciever_head)
		emit_layer, emit_head = get_head_idx(emitter_head)
		
		if args.random_emitter:
			random_head_sets = []
			for i_l in range(0, emit_layer):
				for i_h  in range(0, model.config.num_attention_heads):
					random_head_sets.append((i_l, i_h))
			
			if len(random_head_sets) > 0:
				emit_layer, emit_head = random.choice(random_head_sets)
				print(f"Do intervene random head: weight={weight}, (emit_layer, emit_head) ={(emit_layer, emit_head)}, role={roles}")
		
		if args.random_receiver:
			random_head_sets = []
			for i_l in range(rec_layer+1, model.config.num_hidden_layers):
				for i_h  in range(0, model.config.num_attention_heads):
					random_head_sets.append((i_l, i_h))
			if len(random_head_sets) > 0:
				rec_layer, rec_head = random.choice(random_head_sets)
				print(f"Do intervene random head: weight={weight}, (rec_layer, rec_head) ={(rec_layer, rec_head )}, role={roles}")


		if "microsoft/phi" in args.model_name:
			head_dim = model.config.hidden_size // model.config.num_attention_heads
			query_pos = model.config.num_attention_heads * head_dim
			phi_config = model.config 
			query_positions = (0,  query_pos)
			key_positions = (query_pos,  query_pos + phi_config.num_key_value_heads * head_dim)
			value_positions = (query_pos + phi_config.num_key_value_heads * head_dim, query_pos + 2*phi_config.num_key_value_heads * head_dim)
		else:
			query_positions = (0,0)
			key_positions = (0,0)
			value_positions = (0,0)
			head_dim = model.config.head_dim
		roles = set(roles) if roles is not None else set()

		# Dictionary cache activations 
		cache = {'inspect_heads': None }

		# compute num_key_value_groups
		actual_num_heads = model.config.num_key_value_heads
		group_size = model.config.num_attention_heads // model.config.num_key_value_heads
		
		def check_condition(_sample_idx):
			if global_signals['applying_intervention_with_role'][_sample_idx] is None:
				return False 
			
			check_set = set(global_signals['applying_intervention_with_role'][_sample_idx].split("|"))
			if len(check_set.intersection(roles)) > 0:
				return True
			else:
				return False
				
		# Hook 1: Cache inspect_heads from middle layer
		def hook_cache_emitter_head_output(module, input): 
				
			batch_size = input[0].shape[0]  if isinstance(input, tuple) else input.shape[0]
			attn_output = input[0] if isinstance(input, tuple) else input
			
			do_cache = False
			for sample_idx in range(batch_size):
				if check_condition(sample_idx):
					do_cache = True
					break

			if do_cache:
				inspect_heads = torch.zeros_like(attn_output, device=attn_output.device)
				cache['circuit_edges'] = (emitter_head, reciever_head)
				cache['roles'] = roles
				for sample_idx in range(batch_size):
					if check_condition(sample_idx):
						inspect_heads = torch.zeros_like(attn_output, device=attn_output.device)
						inspect_heads[sample_idx, -1, emit_head*head_dim:(emit_head+1)*head_dim] = \
							attn_output[sample_idx, -1, emit_head*head_dim:(emit_head+1)*head_dim]
						
				with torch.no_grad(): 
					inspect_heads_projected = F.linear(inspect_heads, module.weight, module.bias)
				cache['inspect_heads'] = inspect_heads_projected.detach().clone()
					
			return None  
		 
		def hook_modify_reciever_head_output(module, input, output):
			
			hidden_states = output[0] if isinstance(output, tuple) else output
			modified_hidden = hidden_states
			batch_size = input[0].shape[0]  if isinstance(input, tuple) else input.shape[0]
			do_modify = False
			for sample_idx in range(batch_size):
				if check_condition(sample_idx):
					do_modify = True
					break

			if do_modify:
				for sample_idx in range(batch_size):
					if check_condition(sample_idx):
						# if cache['inspect_heads'] is not None:
						modified_hidden[sample_idx] = hidden_states[sample_idx] + weight*cache['inspect_heads'][sample_idx]
				cache ['inspect_heads'] = None
			
			# Return modified output
			if isinstance(output, tuple):
				return (modified_hidden,) + output[1:]
			else:
				return modified_hidden
 
		def hook_modify_reciever_head_input(module, input, output, mod_dim_start, mod_dim_end):
			# 
			"""
			### code in phi model 
			qkv = self.qkv_proj(hidden_states) <<< ----- hook in here 
			query_pos = self.config.num_attention_heads * self.head_dim
			query_states = qkv[..., :query_pos]
			key_states = qkv[..., query_pos : query_pos + self.num_key_value_heads * self.head_dim]
			value_states = qkv[..., query_pos + self.num_key_value_heads * self.head_dim :]

			query_states = query_states.view(hidden_shape).transpose(1, 2)
			key_states = key_states.view(hidden_shape).transpose(1, 2)
			value_states = value_states.view(hidden_shape).transpose(1, 2)
			"""
			
			attn_v = output[0] if isinstance(output, tuple) else output
			modified_output = attn_v
			batch_size = output[0].shape[0]  if isinstance(output, tuple) else output.shape[0]
			# do_modify = False
			# for sample_idx in range(batch_size):
			# 	if check_condition(sample_idx):
			# 		do_modify = True
			# 		break

			# if do_modify:
			# with torch.no_grad(): 

			for sample_idx in range(batch_size):
				if check_condition(sample_idx):
					emit_head_proj = F.linear(cache['inspect_heads'][sample_idx], module.weight, module.bias) 
					modified_output[sample_idx, -1, mod_dim_start:mod_dim_end]+= \
						weight*emit_head_proj[-1, mod_dim_start:mod_dim_end]
			
			# Return modified output
			if isinstance(output, tuple):
				return (modified_output,) + output[1:]
			else:
				return modified_output
			 
			
		def hook_modify_reciever_head_input_value(module, input, output):
			mod_dim_start = value_positions[0] + int(rec_head//group_size)*head_dim
			mod_dim_end = value_positions[0] + (rec_head // group_size + 1)*head_dim
			return hook_modify_reciever_head_input(module, input, output, mod_dim_start, mod_dim_end)
		
		def hook_modify_reciever_head_input_key(module, input, output):
			mod_dim_start = key_positions[0] + int(rec_head//group_size)*head_dim
			mod_dim_end = key_positions[0] + (rec_head // group_size + 1)*head_dim
			return hook_modify_reciever_head_input(module, input, output, mod_dim_start, mod_dim_end)
		
		def hook_modify_reciever_head_input_query(module, input, output):
			mod_dim_start = query_positions[0] + rec_head *head_dim
			mod_dim_end = query_positions[0] + (rec_head + 1)*head_dim
			return hook_modify_reciever_head_input(module, input, output, mod_dim_start, mod_dim_end) 
 


		middle_layer_module = model.get_submodule(f'model.layers.{emit_layer}.self_attn.o_proj')
		hook_handle_1 = middle_layer_module.register_forward_pre_hook(hook_cache_emitter_head_output)
		hook_handles.append(hook_handle_1)

		# middle_layer_module = model.get_submodule(f'model.layers.{rec_layer}.self_attn.o_proj')
		# hook_handle_2 = middle_layer_module.register_forward_hook(hook_modify_reciever_head_output)
		# hook_handles.append(hook_handle_2)
		
		if "phi" in args.model_name:
			middle_layer_module = model.get_submodule(f'model.layers.{rec_layer}.self_attn.qkv_proj') 
			hook_handle_2 = middle_layer_module.register_forward_hook(hook_modify_reciever_head_input_query)
			hook_handles.append(hook_handle_2)
			hook_handle_2 = middle_layer_module.register_forward_hook(hook_modify_reciever_head_input_key)
			hook_handles.append(hook_handle_2)
			hook_handle_2 = middle_layer_module.register_forward_hook(hook_modify_reciever_head_input_value)
			hook_handles.append(hook_handle_2)
		else:
			middle_layer_module = model.get_submodule(f'model.layers.{rec_layer}.self_attn.q_proj')
			hook_handle_2 = middle_layer_module.register_forward_hook(hook_modify_reciever_head_input_query)
			hook_handles.append(hook_handle_2)
			middle_layer_module = model.get_submodule(f'model.layers.{rec_layer}.self_attn.k_proj')
			hook_handle_2 = middle_layer_module.register_forward_hook(hook_modify_reciever_head_input_key)
			hook_handles.append(hook_handle_2)
			middle_layer_module = model.get_submodule(f'model.layers.{rec_layer}.self_attn.v_proj')
			hook_handle_2 = middle_layer_module.register_forward_hook(hook_modify_reciever_head_input_value)
			hook_handles.append(hook_handle_2)



	if args.intervention == "disable_head" and len(args.disable_head_idx) > 0: 
		do_intervene_head(args.disable_head_idx, weight=args.weight_disable_head) 
	elif args.intervention == "accum_circuit": 

		model_id = args.model_name.split("/")[-1]
		strong_flow_threshold = 0.005 

		all_path_files = []
		circuit_roles = ['premise_selection_termination', "traversal_alg", 'rule_selection', 'premise_selection', ]
		for r in circuit_roles:
			path_patching_folder = args.patch_folder+"/../path_patching/*/path_patching_including_prev_tok_fixed/"
			all_path_files += list(glob.glob(f'{path_patching_folder}/{model_id}*{r}/path-patching/indirect_effect_logit.pt'))
		print(all_path_files)
		circuit = get_circuit(all_path_files, strong_flow_threshold=strong_flow_threshold)
		circuit = keep_top_k_circuit(circuit, k=10)

 
		# circuit = get_circuit(all_path_files, strong_flow_threshold, topk=args.fv_top_n_heads)
		# {'source_infer_token': {},
		# 'go_next_source_infer_token': {'12-12': {'15-0': 0.0125244140625, '20-21': 0.0111895751953125}},
		# 'rule_id': {'12-12': {'15-21': 0.00521484375}, '15-21': {'26-26': 0.00935546875, '30-17': 0.007607421875}, '19-5': {'20-21': 0.00501953125}}
		# }

		emitter_reciver_headpairs = {}
		for infor_type, head_pairs in circuit.items():
			for emit_head, rec_heads in head_pairs.items():
				for rec_head, score in rec_heads.items():
					if (emit_head, rec_head) not in emitter_reciver_headpairs:
						emitter_reciver_headpairs[(emit_head, rec_head)] = set()
					emitter_reciver_headpairs[(emit_head, rec_head)].add(infor_type)
		for (emit_head, rec_head), roles in emitter_reciver_headpairs.items():
			emit_layer_check = int(emit_head.split("-")[0])
			if args.limit_circuit_intervention_layer is not None:
				if emit_layer_check >= args.limit_circuit_intervention_layer:
					do_intervene_head_by_accumulating(emit_head, rec_head, roles, weight=args.weight_strengthen_head)
			else:
				do_intervene_head_by_accumulating(emit_head, rec_head, roles, weight=args.weight_strengthen_head)
				
	elif args.intervention == "disable_multi_heads":
		if args.head_roles is not None:
			data_head_roles = json.load(open(args.head_roles))
		else:
			roles=args.head_roles_filter.split(",")
			head_role_by_ap, heads_role_by_prev_tok, heads_role_by_causal_span = get_head_roles_by_logits(model_name=args.model_name, topk=args.topk_head_role, 
																					   roles=roles,
																					   patch_folder=args.patch_folder)
			data_head_roles = head_role_by_ap
			print(len(head_role_by_ap), head_role_by_ap)

		args._data_head_roles = data_head_roles

		print(data_head_roles)
		for head_idx, roles in data_head_roles.items():
			roles = [e[2:] for e in roles if e.startswith("!!")]
			if len(roles) > 0:
				do_intervene_head(head_idx, roles, weight=args.weight_disable_head) 
		
		for head_idx, roles in data_head_roles.items():
			roles = [e for e in roles if not e.startswith("!!")]
			if len(roles) > 0:
				do_intervene_head(head_idx, roles, weight=args.weight_strengthen_head) 
	return hook_handles

def compute_ranking_scores_by_diff_rate_old(target_tok_in_patched, target_tok_in_clean, target_tok_in_corrupt, corrupt_tok_in_clean, corrupt_tok_in_corrupt, corrupt_tok_in_patched, noise_threshold, clean_prob_threshold=None):

	delta_patched = [t_patch-c_patch  for t_patch, t_clean, t_corrupt, c_clean, c_corrupt, c_patch in zip(target_tok_in_patched, target_tok_in_clean, target_tok_in_corrupt, corrupt_tok_in_clean, corrupt_tok_in_corrupt, corrupt_tok_in_patched)  ]
	delta_clean = [t_clean-c_clean  for t_patch, t_clean, t_corrupt, c_clean, c_corrupt, c_patch in zip(target_tok_in_patched, target_tok_in_clean, target_tok_in_corrupt, corrupt_tok_in_clean, corrupt_tok_in_corrupt, corrupt_tok_in_patched)]
	delta_corrupt = [t_corrupt-c_corrupt  for t_patch, t_clean, t_corrupt, c_clean, c_corrupt, c_patch in zip(target_tok_in_patched, target_tok_in_clean, target_tok_in_corrupt, corrupt_tok_in_clean, corrupt_tok_in_corrupt, corrupt_tok_in_patched)] 

	# ranking_scores = [(d_patch-d_corrupt) / (d_clean-d_corrupt) for d_patch, d_clean, d_corrupt,  t_patch, t_clean, t_corrupt, c_clean, c_corrupt, c_patch in zip(delta_patched, delta_clean, delta_corrupt, target_tok_in_patched, target_tok_in_clean, target_tok_in_corrupt, corrupt_tok_in_clean, corrupt_tok_in_corrupt, corrupt_tok_in_patched) \
	# 	if  abs(d_clean-d_corrupt) > noise_threshold ]
	ranking_scores = [(d_patch-d_corrupt) / (d_clean-d_corrupt) for d_patch, d_clean, d_corrupt,  t_patch, t_clean, t_corrupt, c_clean, c_corrupt, c_patch in zip(delta_patched, delta_clean, delta_corrupt, target_tok_in_patched, target_tok_in_clean, target_tok_in_corrupt, corrupt_tok_in_clean, corrupt_tok_in_corrupt, corrupt_tok_in_patched) \
		if  abs(t_clean-c_clean) > (clean_prob_threshold if clean_prob_threshold is not None else -1000000) \
			and abs(d_clean-d_corrupt) > noise_threshold]
	return [e.item() if isinstance(e, torch.Tensor) else e for e in ranking_scores]

  
def is_weak_corrupted_pair(t_corrupt, t_clean, c_corrupt, c_clean, weak_corrupt_pair_threshold=0.5):
	logit_diff_clean = t_clean - c_clean
	logit_diff_corrupt = t_corrupt - c_corrupt
	if isinstance(t_corrupt, torch.Tensor):
		return ~((logit_diff_clean-logit_diff_corrupt >= weak_corrupt_pair_threshold) & (logit_diff_clean > weak_corrupt_pair_threshold))
	return not ((logit_diff_clean-logit_diff_corrupt >= weak_corrupt_pair_threshold) and (logit_diff_clean > weak_corrupt_pair_threshold))

def compute_ranking_scores_by_diff_rate(target_tok_in_patched, target_tok_in_clean, target_tok_in_corrupt, corrupt_tok_in_clean, corrupt_tok_in_corrupt, corrupt_tok_in_patched, noise_threshold=0.5, clean_prob_threshold=None):

	delta_patched = [t_patch-c_patch  for t_patch, t_clean, t_corrupt, c_clean, c_corrupt, c_patch in zip(target_tok_in_patched, target_tok_in_clean, target_tok_in_corrupt, corrupt_tok_in_clean, corrupt_tok_in_corrupt, corrupt_tok_in_patched)  ]
	delta_clean = [t_clean-c_clean  for t_patch, t_clean, t_corrupt, c_clean, c_corrupt, c_patch in zip(target_tok_in_patched, target_tok_in_clean, target_tok_in_corrupt, corrupt_tok_in_clean, corrupt_tok_in_corrupt, corrupt_tok_in_patched)]
	delta_corrupt = [t_corrupt-c_corrupt  for t_patch, t_clean, t_corrupt, c_clean, c_corrupt, c_patch in zip(target_tok_in_patched, target_tok_in_clean, target_tok_in_corrupt, corrupt_tok_in_clean, corrupt_tok_in_corrupt, corrupt_tok_in_patched)] 
 
	ranking_scores = []
	for d_patch, d_clean, d_corrupt,  t_patch, t_clean, t_corrupt, c_clean, c_corrupt, c_patch in zip(delta_patched, delta_clean, delta_corrupt, target_tok_in_patched, target_tok_in_clean, target_tok_in_corrupt, corrupt_tok_in_clean, corrupt_tok_in_corrupt, corrupt_tok_in_patched):
		if is_weak_corrupted_pair(t_corrupt, t_clean, c_corrupt, c_clean, weak_corrupt_pair_threshold=noise_threshold):
			# weak corrupted 
			continue
		score = (d_patch-d_corrupt) / (d_clean-d_corrupt)
		ranking_scores.append(score) 
	
	return [e.item() if isinstance(e, torch.Tensor) else e for e in ranking_scores]

def get_indirect_mt_logits(indirect_path, topk=5, key_check='logit', return_df=False, noise_threshold=0.5, clean_prob_threshold=None):
	indirect_folder = "/".join(indirect_path.split("/")[:-1])
	org_indirect_effect = torch.load(open(indirect_path.replace(".pt", "")+"_tensor.pt", "rb")) 
	# d_prob_old = org_indirect_effect[f'target_tok_{key_check}_in_patched'] - org_indirect_effect[f'target_tok_{key_check}_in_corrupt']


	# mask = (org_indirect_effect[f'target_tok_{key_check}_in_corrupt'] > noise_threshold).squeeze()
	# check_ranking_scores = ((	
	# 	(org_indirect_effect[f'target_tok_{key_check}_in_patched'] -  org_indirect_effect[f'target_tok_{key_check}_in_corrupt'])  / org_indirect_effect[f'target_tok_{key_check}_in_corrupt'] 
	# 	# + (org_indirect_effect['target_corrupt_tok_logit_in_corrupt'] -  org_indirect_effect['target_corrupt_tok_logit_in_patched']) / org_indirect_effect['target_corrupt_tok_logit_in_patched'] 
 	# ) )[mask]
	t_corrupt, t_clean, c_corrupt, c_clean = org_indirect_effect[f'target_tok_{key_check}_in_corrupt'], \
		org_indirect_effect[f'target_tok_{key_check}_in_clean'], \
		org_indirect_effect[f'target_corrupt_tok_{key_check}_in_corrupt'], \
		org_indirect_effect[f'target_corrupt_tok_{key_check}_in_clean']

	delta_patched = org_indirect_effect[f'target_tok_{key_check}_in_patched'] - org_indirect_effect[f'target_corrupt_tok_{key_check}_in_patched']
	delta_clean = org_indirect_effect[f'target_tok_{key_check}_in_clean'] - org_indirect_effect[f'target_corrupt_tok_{key_check}_in_clean']
	delta_corrupt = org_indirect_effect[f'target_tok_{key_check}_in_corrupt'] - org_indirect_effect[f'target_corrupt_tok_{key_check}_in_corrupt']
 
	mask = ~(is_weak_corrupted_pair(t_corrupt, t_clean, c_corrupt, c_clean, weak_corrupt_pair_threshold=noise_threshold)).squeeze()
	check_ranking_scores = (	
		(delta_patched -  delta_corrupt)  / (delta_clean - delta_corrupt)
 	) [mask]

	print(f"count valid ({noise_threshold:.1f})/total sample: {sum(mask.flatten())} /{delta_patched.shape[0]} ")
	indirect_effect_score_by_diff = check_ranking_scores.cpu().mean(dim=0)
	top_heads = get_topk(indirect_effect_score_by_diff , top_k=topk)


	run_configs = json.load(open(f'{indirect_folder}/run_config.json'))
	model_name = run_configs['model_name']
	model_config =  AutoConfig.from_pretrained(model_name)
	n_layers = model_config.num_hidden_layers
	n_heads = model_config.num_attention_heads
	df_data_prediction = []
	for i_layer in range(n_layers):
		for i_head in range(n_heads):  
	
			df_data_prediction.append({
				"layer": i_layer, 
				"head": i_head,
				"role": run_configs["out_id"], 
				"n_clean_samples": check_ranking_scores.shape[0],
				f'{key_check}_scores' : indirect_effect_score_by_diff[i_layer,i_head].item(),
			}) 

	if return_df:
		return indirect_effect_score_by_diff, indirect_folder, top_heads, pd.DataFrame(df_data_prediction)
	return indirect_effect_score_by_diff, indirect_folder, top_heads

def old_get_indirect_mt_logits(indirect_path, topk=5, key_check='logit', return_df=False, noise_threshold=0.5, clean_prob_threshold=None):
	df_data_prediction = []
	indirect_path_org = indirect_path
	if clean_prob_threshold is not None:
		cl_threshold_str = f"_cl{clean_prob_threshold}"
	else:
		cl_threshold_str = ""

	indirect_path = indirect_path.replace(".pt", "")+ f"top{topk}_key-{key_check}_threshold{noise_threshold}{cl_threshold_str}_agg.pt"
	indirect_folder = "/".join(indirect_path.split("/")[:-1])

	run_configs = json.load(open(f'{indirect_folder}/run_config.json'))
	model_name = run_configs['model_name']
	model_config =  AutoConfig.from_pretrained(model_name)
	org_indirect_effect = torch.load(open(indirect_path_org, "rb"), map_location='cpu') 
	n_layers = model_config.num_hidden_layers
	n_heads = model_config.num_attention_heads
	run_ids = list(org_indirect_effect.keys())
	n_sample = len([e  for e in run_ids if re.match(r"run_\d+", e) ])

	corrupt_tok_in_clean = [org_indirect_effect[f'run_{i_sample}'][f'target_corrupt_tok_{key_check}_in_clean'] for i_sample in range(n_sample)  ]
	corrupt_tok_in_corrupt = [org_indirect_effect[f'run_{i_sample}'][f'target_corrupt_tok_{key_check}_in_corrupt'] for i_sample in range(n_sample)  ]
	target_tok_in_clean = [org_indirect_effect[f'run_{i_sample}'][f'target_tok_{key_check}_in_clean'] for i_sample in range(n_sample)  ]
	target_tok_in_corrupt = [org_indirect_effect[f'run_{i_sample}'][f'target_tok_{key_check}_in_corrupt'] for i_sample in range(n_sample) ]

	n_clean_samples = None
	if os.path.exists(indirect_path):
		print(f"- Load cached : {indirect_path}")
		indirect_effect_score_by_diff = torch.load(open(indirect_path, "rb"), map_location='cpu') 
	else:

		indirect_effect_score_by_diff = torch.zeros((1, n_layers, n_heads))

		flags = [org_indirect_effect[f'run_{i_sample}']['is_weak_corrupted_sample']  for i_sample in range(n_sample) ]

		for i_layer in range(n_layers):
			for i_head in range(n_heads):  
		
				target_tok_in_patched = [org_indirect_effect[f'run_patched_{(i_sample, i_layer, i_head)}'][f'target_tok_{key_check}_in_patched'] for i_sample in range(n_sample) ]
				corrupt_tok_in_patched = [org_indirect_effect[f'run_patched_{(i_sample, i_layer, i_head)}'][f'target_corrupt_tok_{key_check}_in_patched'] for i_sample in range(n_sample) ]
				ranking_scores = compute_ranking_scores_by_diff_rate(target_tok_in_patched, target_tok_in_clean, target_tok_in_corrupt, 
										corrupt_tok_in_clean, corrupt_tok_in_corrupt, corrupt_tok_in_patched,
										noise_threshold=noise_threshold)
				n_clean_samples = len(ranking_scores)

				df_data_prediction.append({
					"layer": i_layer, 
					"head": i_head,
					"role": run_configs["out_id"], 
					"n_clean_samples": n_clean_samples,
					f'{key_check}_scores' : sum(ranking_scores)/len(ranking_scores),
				})
				indirect_effect_score_by_diff[0, i_layer, i_head] =  sum(ranking_scores) / len(ranking_scores)

		torch.save(indirect_effect_score_by_diff, indirect_path)

	print("count clean sample: ", n_clean_samples)
	indirect_effect_score_by_diff = indirect_effect_score_by_diff.cpu().mean(dim=0)
	top_heads = get_topk(indirect_effect_score_by_diff , top_k=topk)
	df_data_prediction = pd.DataFrame(df_data_prediction)
	if return_df:
		return indirect_effect_score_by_diff, indirect_folder, top_heads, df_data_prediction
	return indirect_effect_score_by_diff, indirect_folder, top_heads

def get_indirect_mt(indirect_path, topk=5):
	indirect_folder = "/".join(indirect_path.split("/")[:-1])
	org_synonym_indirect_effect = torch.load(open(indirect_path, "rb"), map_location='cpu') 
	org_synonym_indirect_effect = org_synonym_indirect_effect.cpu().mean(dim=0)
	synonym_indirect_effect = org_synonym_indirect_effect 
	top_heads = get_topk(synonym_indirect_effect , top_k=topk)
	return synonym_indirect_effect, indirect_folder, top_heads

def load_data_pair_clean_corrupt(data_pairs, tokenizer, device, clean_prompt_key='clean', corrupt_prompt_key='corrupt', patching_including_corrupt_prev_tok=False):
	if isinstance( data_pairs, list):
		batch_size = len(data_pairs)
	else:
		batch_size = 1
	
	corrupt_token_id_of_interest_arr = []
	token_id_of_interest_arr = []
	corrupt_prompt_string_arr = []
	clean_prompt_string_arr = []
	full_clean_prompt_string_arr = []
	full_corrupt_prompt_string_arr = []
	for data_pair in data_pairs:
		# input prompt which do NOT contain token of interest
		corrupt_prompt_string = data_pair['clean-corrupt-pair'][corrupt_prompt_key]
		end_corrupt_prompt_pos = data_pair['clean-corrupt-pair']['key_token_positions']['logit_diff_spans'][0][0] # take the content before checking logits point 
		corrupt_prompt_string = corrupt_prompt_string[:end_corrupt_prompt_pos].strip()
		corrupt_prompt_string_arr.append(corrupt_prompt_string)
		
		clean_prompt_string = data_pair['clean-corrupt-pair'][clean_prompt_key]
		end_clean_prompt_pos = data_pair['clean-corrupt-pair']['key_token_positions']['logit_diff_spans'][0][0] # take the content before checking logits point 
		clean_prompt_string = clean_prompt_string[:end_clean_prompt_pos].strip()
		clean_prompt_string_arr.append(clean_prompt_string)

		# full prompt containing token of interest
		full_corrupt_prompt_string = data_pair['clean-corrupt-pair'][corrupt_prompt_key]
		end_full_corrupt_prompt_pos = data_pair['clean-corrupt-pair']['key_token_positions']['logit_diff_spans'][-1][-1] # take the first token of checking logits point 
		full_corrupt_prompt_string = full_corrupt_prompt_string[:end_full_corrupt_prompt_pos].strip()
		full_corrupt_inputs = tokenizer([full_corrupt_prompt_string], return_tensors='pt').to(device) 	# >>> only encode 1 sample
		full_corrupt_prompt_string_arr.append(full_corrupt_prompt_string)
		corrupt_token_id_of_interest_arr.append(full_corrupt_inputs.input_ids[0][-1].to(device))  		# full_corrupt_inputs.input_ids[0] because >>> only encode 1 sample

		full_clean_prompt_string = data_pair['clean-corrupt-pair'][clean_prompt_key]
		end_full_clean_prompt_pos = data_pair['clean-corrupt-pair']['key_token_positions']['logit_diff_spans'][-1][-1] # take the first token of checking logits point 
		full_clean_prompt_string = full_clean_prompt_string[:end_full_clean_prompt_pos].strip()			
		full_clean_inputs = tokenizer([full_clean_prompt_string], return_tensors='pt', return_offsets_mapping=True).to(device)	# >>> only encode 1 sample
		full_clean_prompt_string_arr.append(full_clean_prompt_string)
		token_id_of_interest_arr.append(full_clean_inputs.input_ids[0][-1].to(device))					# full_corrupt_inputs.input_ids[0] because >>> only encode 1 sample

	corrupt_inputs = tokenizer(corrupt_prompt_string_arr, return_tensors='pt', padding_side='right', padding=True).to(device) 
	clean_inputs = tokenizer(clean_prompt_string_arr, return_tensors='pt', padding_side='right', padding=True, return_offsets_mapping=True).to(device) 

	token_patching_positions_arr = [[] for i in range(batch_size)]
	idx_token_patching_map_arr = [{} for i in range(batch_size)]
	for i_sample in range(batch_size):
		data_pair = data_pairs[i_sample]
		idx_pos = 0 
		print(f"[+++] idx_token_patching_span (sample {i_sample}/{batch_size}) ([{clean_prompt_key}]->{corrupt_prompt_key}) = ")
		scan_spans = data_pair['clean-corrupt-pair']['key_token_positions']['causal_spans']
		if patching_including_corrupt_prev_tok:
			_text_span_last_index = len(clean_prompt_string_arr[i_sample])
			print(f"[+++] patching_including_corrupt_prev_tok: {(_text_span_last_index-1, _text_span_last_index)}")
			scan_spans.append([_text_span_last_index-1, _text_span_last_index])

		for start_index, end_index in scan_spans:
			tok_pos_range = mapping_offset_to_idx2(start_index, end_index, clean_inputs.offset_mapping[i_sample]) 
			for tok_patch_pos in range(tok_pos_range[0], tok_pos_range[1]):
				token_patching_positions_arr[i_sample].append(tok_patch_pos) 
				idx_token_patching_map_arr[i_sample][tok_patch_pos] = idx_pos
				idx_pos+=1

			print(
				f"span = offsets({start_index}, {end_index})[{tok_pos_range[0]} -> {tok_pos_range[1]}]",
				"span in clean = ",
				tokenizer.decode(clean_inputs.input_ids[i_sample][tok_pos_range[0]: tok_pos_range[1]]), 
				"span in corrupt = ",
				tokenizer.decode(corrupt_inputs.input_ids[i_sample][tok_pos_range[0]: tok_pos_range[1]]), 
			)

	return clean_inputs, corrupt_inputs, full_clean_prompt_string_arr, full_corrupt_prompt_string_arr, \
				token_id_of_interest_arr, corrupt_token_id_of_interest_arr, idx_token_patching_map_arr, token_patching_positions_arr

def load_first_circuit_eval(all_files, draw_fig=True):

	all_files.sort()

	all_data = []
	stats_count_meaning_sample = {}
	for file_check in all_files:
		folder_check = "/".join(file_check.split("/")[:-1])
		config = json.load(open(f'{folder_check}/run_config.json'))
		model_name = config['model_name']
		role = config['out_id']

		try:
			results = torch.load(file_check)
		except:
			print(f"[---] File error: {file_check}")
			continue
			
		target_tok_probs_in_clean = [v['target_tok_prob_in_clean'] for k, v in results[2].items() if not v['is_weak_corrupted_sample']]
		stats_count_meaning_sample[folder_check] = len(target_tok_probs_in_clean)

		target_tok_probs_in_corrupt = [v['target_tok_prob_in_corrupt'] for k, v in results[2].items() if not v['is_weak_corrupted_sample']]
		target_tok_probs_in_patched = [v['target_tok_prob_in_patched'] for k, v in results[2].items() if not v['is_weak_corrupted_sample']]
		flags = [v['is_weak_corrupted_sample'] for k, v in results[2].items() if 'run_patch_' not in k]
		gold_score = sum(target_tok_probs_in_clean) / len(target_tok_probs_in_clean)
		base_score = sum(target_tok_probs_in_corrupt) / len(target_tok_probs_in_corrupt)
		patched_score = sum(target_tok_probs_in_patched) / len(target_tok_probs_in_patched)
	
		
		top_k = len(results[1])
		top_heads = results[1]
		scores = [e for flag, e in zip(flags, results[0]) if flag==False]
		prob_scores = [(patch_v-corrupt_v) / (clean_v-corrupt_v) for patch_v, clean_v, corrupt_v in zip(target_tok_probs_in_patched, target_tok_probs_in_clean, target_tok_probs_in_corrupt) \
			 if abs(clean_v-corrupt_v) >=0.02 ]
		
		logit_scores = [logit_score for logit_score, flag, patch_v, clean_v, corrupt_v in zip(results[0], flags, target_tok_probs_in_patched, target_tok_probs_in_clean, target_tok_probs_in_corrupt) \
			 if abs(clean_v-corrupt_v) >=0.02 and flag==False ]
		

		# scores = [e for flag, e in zip(flags, results[0]) if flag==False]
		# scores = [e for flag, e in zip(flags, results[0]) if flag==False]
		# print(len(scores))
		avg_score = sum(logit_scores) / len(logit_scores)
		all_data.append({"role": role, "model_name": model_name, "top_k": top_k, 'top_heads': top_heads, 'score_type': \
						'sufficient_select_by_prob' if '/eval_sufficient_by_prob/' in file_check else \
						'sufficient_200' if ('/eval_circuit_200/' in file_check and 'sufficient_scores_top' in file_check) else \
						'necessity_200' if ('/eval_circuit_200/' in file_check and 'necessity_scores_top' in file_check) else \
					    'sufficient' if 'sufficient_scores_top' in file_check else \
						'necessity' if 'necessity_scores_top' in file_check else \
						None,
					"logit_score": sum(logit_scores) / len(logit_scores), 
				   "prob_score": sum(prob_scores) / len(prob_scores),
				   'target_tok_probs_in_clean': gold_score, 'target_tok_prob_in_corrupt': base_score, 'target_tok_prob_in_patched': patched_score})

	return all_data

def rerank_first_eval(model_name, role_check, all_files_eval_reading_head):
	print(all_files_eval_reading_head)
	all_data = load_first_circuit_eval(all_files=all_files_eval_reading_head)

	df_stats  = pd.DataFrame(all_data)
	df_rank = df_stats[(df_stats['model_name'] == model_name) & (df_stats['role'] == role_check)] .sort_values(by='top_k', ascending=True) .reset_index()
	diff_v = 0
	score_values =  df_rank['logit_score'].values
	head_diff_scores = [0]
	for idx in range(1, len(score_values)):
		diff_v = score_values[idx] - score_values[idx-1]
		head_diff_scores.append(diff_v)
	head_diff_scores

	head_indexes =  list(df_rank['top_heads'].values)+[]
	count_exp = len(head_indexes)
	for idx in range(1, count_exp):
		head_indexes[idx] = head_indexes[idx][-1]
	df_rank['head_indexes'] = head_indexes
	df_rank['head_diff_scores'] = head_diff_scores
	df_rank = df_rank.sort_values(by='head_diff_scores', ascending=False) .reset_index()
	return df_rank['head_indexes'] .values.tolist()

def eval_patch_circuit(model, tokenizer, MODEL_CONFIG, mean_activations, data_folder, data_prompt_path, circuit,
					   	patch_on_clean_fw_pass, # True for necessity and False for sufficient 
						  clean_prompt_key='clean', corrupt_prompt_key='corrupt',
						 _batch_size = 4):
	model_config = MODEL_CONFIG
	model.eval()

	# Get sentence and token labels
	data_shuffle = json.load(open(data_prompt_path))
	N_TRIALS = len(data_shuffle)
	os.makedirs(data_folder, exist_ok=True)

	# If the model already prepends a bos token by default, we don't want to add one
	# prepend_bos = False if MODEL_CONFIG['prepend_bos'] else True
	logits_results = {}


	# pickle.dump(data_shuffle, open(f"{data_folder}/data_indirect_effect.pkl", "wb") )
	scores = []
	

	for sample_idx in tqdm(range(0, N_TRIALS, _batch_size)):  

		# clean_inputs, corrupt_inputs, clean_prompt_string, corrupt_prompt_string, \
		# 	token_id_of_interest, corrupt_token_id_of_interest, idx_token_patching_map, token_patching_positions = \
		clean_inputs, corrupt_inputs, full_clean_prompt_string_arr, full_corrupt_prompt_string_arr, \
				token_id_of_interest_arr, corrupt_token_id_of_interest_arr, idx_token_patching_map_arr, token_patching_positions_arr = \
			load_data_pair_clean_corrupt(data_shuffle[sample_idx: sample_idx+_batch_size], tokenizer, model.device, 
								clean_prompt_key=clean_prompt_key, 
								corrupt_prompt_key=corrupt_prompt_key)
		batch_size = clean_inputs.input_ids.shape[0]
		batch_lengths = clean_inputs['attention_mask'].sum(dim=1)  

		# Clean Run of Baseline:
		with torch.no_grad():
			corrupt_output = model(**corrupt_inputs).logits[torch.arange(batch_size, device=model.device),batch_lengths-1,:]
			corrupt_probs = torch.softmax(corrupt_output, dim=-1)

			clean_output = model(**clean_inputs).logits[torch.arange(batch_size, device=model.device),batch_lengths-1,:] 
			clean_probs = torch.softmax(clean_output, dim=-1)
 
		# For every layer, head, token combination perform the replacement & track the change in meaningful tokens
		# for layer in range(model_config['n_layers']):
		intervention_locations_arr = [ ]  
		for _token_patching_positions in token_patching_positions_arr:
			intervention_locations = []
			head_hook_layers = []
			for (layer, head_n) in circuit:
				head_hook_layers.append(model_config['attn_hook_names'][layer])
				intervention_locations.extend([(layer, head_n, token_n) for token_n in _token_patching_positions])
			intervention_locations_arr.append(intervention_locations)

		intervention_fn = replace_activation_w_avg(layer_head_token_pairs=intervention_locations_arr, activations=mean_activations[sample_idx:sample_idx+batch_size], 
													model=model, model_config=model_config,
													batched_input=True, idx_map=idx_token_patching_map_arr, last_token_only=False)
		with torch.no_grad():
			with TraceDict(model, layers=head_hook_layers, edit_output=intervention_fn) as td:			
				if patch_on_clean_fw_pass:	
					# for necessity score (similar to path patching)
					patched_output = model(**clean_inputs).logits[torch.arange(batch_size, device=model.device),batch_lengths-1,:].detach() # batch_size x n_tokens x vocab_size, only want last token prediction
				else:
					# for sufficient score (similar to activation patching)
					patched_output = model(**corrupt_inputs).logits[torch.arange(batch_size, device=model.device),batch_lengths-1,:].detach() # batch_size x n_tokens x vocab_size, only want last token prediction

		# TRACK probs of tokens of interest
		for i_batch in range(batch_size):

			clean_prompt_string, corrupt_prompt_string, \
						token_id_of_interest, corrupt_token_id_of_interest, idx_token_patching_map, token_patching_positions = full_clean_prompt_string_arr[i_batch], full_corrupt_prompt_string_arr[i_batch], \
							token_id_of_interest_arr[i_batch], corrupt_token_id_of_interest_arr[i_batch], idx_token_patching_map_arr[i_batch], token_patching_positions_arr[i_batch]

			logits_results.update(cache_values(full_clean_prompt_string_arr, 
										full_corrupt_prompt_string_arr, 
										token_id_of_interest_arr, 
										corrupt_token_id_of_interest_arr, 
										idx_token_patching_map_arr, 
										token_patching_positions_arr,
										i_batch,
										sample_idx,
										clean_inputs,
										clean_output,
										clean_probs,
										corrupt_inputs,
										corrupt_output,
										corrupt_probs,
										tokenizer))
			
			intervention_probs = torch.softmax(patched_output[i_batch], dim=-1).to(model.device) # convert to probability distribution
			target_tok = token_id_of_interest.squeeze()

			logits_results[f"run_{sample_idx+i_batch}"].update({ 
				"target_tok_prob_in_patched": intervention_probs.index_select(0, token_id_of_interest).detach().item(),
				"target_corrupt_tok_prob_in_patched": intervention_probs.index_select(0, corrupt_token_id_of_interest).detach().item(),

				"target_tok_logit_in_patched": patched_output[i_batch].index_select(0, token_id_of_interest).detach().item(),
				"target_corrupt_tok_logit_in_patched": patched_output[i_batch].index_select(0, corrupt_token_id_of_interest).detach().item() 
			})

			delta_clean = logits_results[f"run_{sample_idx+i_batch}"]['target_tok_logit_in_clean'] - \
				logits_results[f"run_{sample_idx+i_batch}"]['target_corrupt_tok_logit_in_clean'] #[logit_clean-tok - logit_corrupt-tok] in clean prompt 
			delta_corrupt = logits_results[f"run_{sample_idx+i_batch}"]['target_tok_logit_in_corrupt'] - \
				logits_results[f"run_{sample_idx+i_batch}"]['target_corrupt_tok_logit_in_corrupt'] #[logit_clean-tok - logit_corrupt-tok] in corrupt prompt 
			delta_patched = logits_results[f"run_{sample_idx+i_batch}"]['target_tok_logit_in_patched'] - \
				logits_results[f"run_{sample_idx+i_batch}"]['target_corrupt_tok_logit_in_patched'] #[logit_clean-tok - logit_corrupt-tok] in patched corrupt prompt 
			
			# score = (intervention_probs-corrupt_probs).index_select(0, target_tok).squeeze().detach().item() / \
			# 	(clean_probs-corrupt_probs).index_select(0, target_tok).squeeze().detach().item()
			if delta_clean-delta_corrupt == 0:
				score = -1000000
				logits_results[f"run_{sample_idx+i_batch}"]['is_weak_corrupted_sample'] = True
			else:
				score = (delta_patched - delta_corrupt) / (delta_clean-delta_corrupt)

			scores.append(score)

		del td
		del intervention_probs, patched_output
		gc.collect()
		torch.cuda.empty_cache() 
 
	return scores, logits_results

def reshape_indirect_mt_logits(indirect_path):
	try:
		indirect_path_reshaped = indirect_path.replace(".pt", "") + "_tensor.pt"
		if os.path.exists(indirect_path_reshaped):
			print(f"- File {indirect_path_reshaped} exists!")
			return 
		
		indirect_path_org = indirect_path
		indirect_folder = "/".join(indirect_path.split("/")[:-1])

		run_configs = json.load(open(f'{indirect_folder}/run_config.json'))
		model_name = run_configs['model_name']
		model_config =  AutoConfig.from_pretrained(model_name)
		org_indirect_effect = torch.load(open(indirect_path_org, "rb"), map_location='cpu')
		n_layers = model_config.num_hidden_layers
		n_heads = model_config.num_attention_heads
		run_ids = list(org_indirect_effect.keys())
		n_sample = len([e  for e in run_ids if re.match(r"run_\d+", e) ])
		device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

		indirect_data = {}
		for key_check in ['logit', 'prob']:
			corrupt_tok_in_clean = [org_indirect_effect[f'run_{i_sample}'][f'target_corrupt_tok_{key_check}_in_clean'] for i_sample in range(n_sample)  ]
			indirect_data[f'target_corrupt_tok_{key_check}_in_clean'] = torch.Tensor(corrupt_tok_in_clean).reshape(n_sample, 1, 1).to(device)
			corrupt_tok_in_corrupt = [org_indirect_effect[f'run_{i_sample}'][f'target_corrupt_tok_{key_check}_in_corrupt'] for i_sample in range(n_sample)  ]
			indirect_data[f'target_corrupt_tok_{key_check}_in_corrupt'] = torch.Tensor(corrupt_tok_in_corrupt).reshape(n_sample, 1, 1).to(device)
			target_tok_in_clean = [org_indirect_effect[f'run_{i_sample}'][f'target_tok_{key_check}_in_clean'] for i_sample in range(n_sample)  ]
			indirect_data[f'target_tok_{key_check}_in_clean'] = torch.Tensor(target_tok_in_clean).reshape(n_sample, 1, 1).to(device)
			target_tok_in_corrupt = [org_indirect_effect[f'run_{i_sample}'][f'target_tok_{key_check}_in_corrupt'] for i_sample in range(n_sample) ]
			indirect_data[f'target_tok_{key_check}_in_corrupt'] = torch.Tensor(target_tok_in_corrupt).reshape(n_sample, 1, 1).to(device)
			
			indirect_data[f'target_tok_{key_check}_in_patched'] =torch.Tensor ([[[org_indirect_effect[f'run_patched_{(i_sample, i_layer, i_head)}'][f'target_tok_{key_check}_in_patched'] \
						for i_head in range(n_heads)]  \
							for i_layer in range(n_layers)] \
								for i_sample in range(n_sample)]).to(device)
			indirect_data[f'target_corrupt_tok_{key_check}_in_patched'] =torch.Tensor([[[org_indirect_effect[f'run_patched_{(i_sample, i_layer, i_head)}'][f'target_corrupt_tok_{key_check}_in_patched'] \
						for i_head in range(n_heads)]  \
							for i_layer in range(n_layers)] \
								for i_sample in range(n_sample)]).to(device)
		print(f"Save {indirect_path_reshaped} ...")
		torch.save(indirect_data, indirect_path_reshaped)
	except Exception as e:
		print(f"An error occurred in `reshape_indirect_mt_logits({indirect_path})`:\n {e}")
		pass

def reshape_indirect_path_mt_logits(indirect_path):
	try:
		indirect_path_reshaped = indirect_path.replace(".pt", "") + "_tensor.pt"
		if os.path.exists(indirect_path_reshaped):
			print(f"- File {indirect_path_reshaped} exists!")
			return 
		
		indirect_path_org = indirect_path
		org_indirect_effect = torch.load(open(indirect_path_org, "rb"), map_location='cpu')
		run_ids = list(org_indirect_effect.keys())
		n_sample = len([e  for e in run_ids if isinstance(e, str) and re.match(r"run_\d+", e) ])
		all_checking_head_pairs = [(e[1], e[2])  for e in run_ids if  isinstance(e, tuple) and (e[0] == 0) ]

		device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

		indirect_data = {}
		indirect_data['head_pairs'] = all_checking_head_pairs
		for key_check in ['logit', 'prob']:
			corrupt_tok_in_clean = [org_indirect_effect[f'run_{i_sample}'][f'target_corrupt_tok_{key_check}_in_clean'] for i_sample in range(n_sample)  ]
			indirect_data[f'target_corrupt_tok_{key_check}_in_clean'] = torch.Tensor(corrupt_tok_in_clean).reshape(n_sample, 1).to(device)
			corrupt_tok_in_corrupt = [org_indirect_effect[f'run_{i_sample}'][f'target_corrupt_tok_{key_check}_in_corrupt'] for i_sample in range(n_sample)  ]
			indirect_data[f'target_corrupt_tok_{key_check}_in_corrupt'] = torch.Tensor(corrupt_tok_in_corrupt).reshape(n_sample, 1).to(device)
			target_tok_in_clean = [org_indirect_effect[f'run_{i_sample}'][f'target_tok_{key_check}_in_clean'] for i_sample in range(n_sample)  ]
			indirect_data[f'target_tok_{key_check}_in_clean'] = torch.Tensor(target_tok_in_clean).reshape(n_sample, 1).to(device)
			target_tok_in_corrupt = [org_indirect_effect[f'run_{i_sample}'][f'target_tok_{key_check}_in_corrupt'] for i_sample in range(n_sample) ]
			indirect_data[f'target_tok_{key_check}_in_corrupt'] = torch.Tensor(target_tok_in_corrupt).reshape(n_sample, 1).to(device)
			
			indirect_data[f'target_tok_{key_check}_in_patched'] =torch.Tensor ([[
				org_indirect_effect[(i_sample, head_pair[0], head_pair[1])] [f'target_tok_{key_check}_in_patched'] \
						for head_pair in all_checking_head_pairs]  \
							for i_sample in range(n_sample)]).to(device)
			indirect_data[f'target_corrupt_tok_{key_check}_in_patched'] =torch.Tensor([[
				org_indirect_effect[(i_sample, head_pair[0], head_pair[1])][f'target_corrupt_tok_{key_check}_in_patched'] \
						for head_pair in all_checking_head_pairs]  \
							for i_sample in range(n_sample)]).to(device)
		print(f"Save {indirect_path_reshaped} ...")
		torch.save(indirect_data, indirect_path_reshaped)
	except Exception as e:
		print(f"An error occurred in `reshape_indirect_mt_logits({indirect_path})`:\n {e}")
		pass

def compute_indirect_mt_for_logical_reasoning(model, tokenizer, MODEL_CONFIG, mean_activations, data_folder, data_prompt_path,
											  _batch_size = 4,
											  clean_corrupt_fw_only=False):
	model_config = MODEL_CONFIG
	model.eval()

	# Get sentence and token labels
	N_TRIALS = 50
	PATH_INDIRECT_MT = f'{data_folder}/indirect_effect.pt'
	PATH_INDIRECT_MT_LOGITS = f'{data_folder}/indirect_effect_logits.pt'
	if os.path.exists(PATH_INDIRECT_MT) or (os.path.exists(PATH_INDIRECT_MT_LOGITS)):
		if clean_corrupt_fw_only:
			logits_results = torch.load(PATH_INDIRECT_MT_LOGITS)
			return logits_results
		
		indirect_effect = torch.load(PATH_INDIRECT_MT)
		data_shuffle = pickle.load(open(f"{data_folder}/data_indirect_effect.pkl", 'rb'))
	else:
		os.makedirs(data_folder, exist_ok=True)
		data_shuffle = json.load(open(data_prompt_path))
		N_TRIALS = len(data_shuffle)

		# If the model already prepends a bos token by default, we don't want to add one
		# prepend_bos = False if MODEL_CONFIG['prepend_bos'] else True
		indirect_effect = torch.zeros(N_TRIALS,MODEL_CONFIG['n_layers'], MODEL_CONFIG['n_heads']).to(model.device)
		logits_results = {}
 
		for sample_idx in tqdm(range(0, N_TRIALS, _batch_size)):
			clean_inputs, corrupt_inputs, full_clean_prompt_string_arr, full_corrupt_prompt_string_arr, \
				token_id_of_interest_arr, corrupt_token_id_of_interest_arr, idx_token_patching_map_arr, token_patching_positions_arr = \
			load_data_pair_clean_corrupt(data_shuffle[sample_idx: sample_idx+_batch_size], tokenizer, model.device)
			batch_lengths = clean_inputs['attention_mask'].sum(dim=1)  
			corrupt_batch_lengths = corrupt_inputs['attention_mask'].sum(dim=1)  
			if sum((batch_lengths - corrupt_batch_lengths).flatten()) != 0:
				print(f"Err: batch_lengths={batch_lengths}, corrupt_batch_lengths={corrupt_batch_lengths}")
				print(f"Err: sample_idx={sample_idx}[0+4] full_clean_prompt_string_arr={full_clean_prompt_string_arr}")

			# recomputed the real value of batch size 
			batch_size = clean_inputs.input_ids.shape[0]

			# Clean Run of Baseline:
			with torch.no_grad():
				corrupt_output = model(**corrupt_inputs).logits[torch.arange(batch_size, device=model.device),corrupt_batch_lengths-1,:]
				corrupt_probs = torch.softmax(corrupt_output, dim=-1)
				clean_output = model(**clean_inputs).logits[torch.arange(batch_size, device=model.device),batch_lengths-1,:]
				clean_probs = torch.softmax(clean_output, dim=-1)

			
			for i_batch in range(batch_size):
				# clean_prompt_string, corrupt_prompt_string, \
				# 		token_id_of_interest, _, _, _ = full_clean_prompt_string_arr[i_batch], full_corrupt_prompt_string_arr[i_batch], \
				# 			token_id_of_interest_arr[i_batch], corrupt_token_id_of_interest_arr[i_batch], idx_token_patching_map_arr[i_batch], token_patching_positions_arr[i_batch]
				
				logits_results.update(cache_values(full_clean_prompt_string_arr, 
							full_corrupt_prompt_string_arr, 
							token_id_of_interest_arr, 
							corrupt_token_id_of_interest_arr, 
							idx_token_patching_map_arr, 
							token_patching_positions_arr,
							i_batch,
							sample_idx,
							clean_inputs,
							clean_output,
							clean_probs,
							corrupt_inputs,
							corrupt_output,
							corrupt_probs,
							tokenizer))

			# do not patching 
			if clean_corrupt_fw_only:
				if len(logits_results) == N_TRIALS:
					torch.save(logits_results, PATH_INDIRECT_MT_LOGITS)
					return logits_results
				continue 

			# For every layer, head, token combination perform the replacement & track the change in meaningful tokens
			for layer in range(0,  model_config['n_layers']):
				head_hook_layer = [model_config['attn_hook_names'][layer]]
				
				for head_n in range(model_config['n_heads']): 
					# batch prepare data 
					intervention_locations_arr = [ ]  
					for _token_patching_positions in token_patching_positions_arr:
						intervention_locations = [(layer, head_n, token_n) for token_n in _token_patching_positions]
						intervention_locations_arr.append(intervention_locations)
							
					# batch infer 
					intervention_fn = replace_activation_w_avg(layer_head_token_pairs=intervention_locations_arr, 
																activations=mean_activations[sample_idx:sample_idx+batch_size], 
																model=model, model_config=model_config,
																batched_input=True, 
																idx_map=idx_token_patching_map_arr, 
																last_token_only=False)
					with torch.no_grad():
						with TraceDict(model, layers=head_hook_layer, edit_output=intervention_fn) as td:		
							output = model(**corrupt_inputs).logits[torch.arange(batch_size, device=model.device),corrupt_batch_lengths-1,:].detach() # batch_size x n_tokens x vocab_size, only want last token prediction
							intervention_probs = torch.softmax(output, dim=-1).to(model.device) # convert to probability distribution

					# batch saving information 
					for i_batch in range(batch_size):
						token_id_of_interest = token_id_of_interest_arr[i_batch]
						corrupt_token_id_of_interest = corrupt_token_id_of_interest_arr[i_batch]
						target_tok = token_id_of_interest.squeeze()
						indirect_effect[sample_idx+i_batch, layer,head_n] = (intervention_probs-corrupt_probs)[i_batch].index_select(0, target_tok).squeeze().detach() 
						logits_results[f"run_patched_{(sample_idx+i_batch, layer,head_n)}"] = { 
							"target_tok_prob_in_patched": intervention_probs[i_batch].index_select(0, token_id_of_interest).detach().clone(),
							"target_corrupt_tok_prob_in_patched": intervention_probs[i_batch].index_select(0, corrupt_token_id_of_interest).detach().clone(),

							"target_tok_logit_in_patched": output[i_batch].index_select(0, token_id_of_interest).detach().clone(),
							"target_corrupt_tok_logit_in_patched": output[i_batch].index_select(0, corrupt_token_id_of_interest).detach().clone() 
						} 

					del td
					del intervention_probs, output
					gc.collect()
					torch.cuda.empty_cache() 

			# exp_sucess = [idx_exp for idx_exp in tqdm(range(N_TRIALS))if idx_exp not in err_idx_exp_list]  
			# indirect_effect = indirect_effect.index_select(0, torch.LongTensor(exp_sucess).to(model.device))[4]

		print("torch.save(indirect_effect,  PATH_INDIRECT_MT) - idx-exp: ",sample_idx)
		pickle.dump(data_shuffle, open(f"{PATH_INDIRECT_MT.replace('.pt', '')+'.pkl'}", "wb") )
		torch.save(logits_results, PATH_INDIRECT_MT_LOGITS)
		torch.save(indirect_effect, PATH_INDIRECT_MT)
		reshape_indirect_mt_logits(PATH_INDIRECT_MT_LOGITS)

	return indirect_effect

def compute_activation_mt_for_logical_reasoning_nobatch (model, tokenizer, MODEL_CONFIG, data_folder, data_prompt_path, prompt_type='clean',cached=True):
	MAX_NUM_CACHED_TOK = 100
	# PATH_DATA_ACTIVATION = f'{data_folder}/mean_activations.pt'
	# PATH_DATA_PROMPT_ACTIVATION = f"{data_folder}/data_activation.pkl" 
	PATH_DATA_ACTIVATION = f'{data_folder}/{prompt_type}_activations.pt'
	PATH_DATA_PROMPT_ACTIVATION = f"{data_folder}/{prompt_type}_data_activation.pkl" 
	if cached and os.path.exists(PATH_DATA_ACTIVATION):
		activation_storage = torch.load(PATH_DATA_ACTIVATION)
		data = pickle.load(open(PATH_DATA_PROMPT_ACTIVATION, 'rb'))
	else:
		os.makedirs(data_folder, exist_ok=True)

		# Get sentence and token labels 
		data_shuffle = json.load(open(data_prompt_path))
		N_TRIALS = len(data_shuffle)
		data = []
		for eee in data_shuffle:
			clean_prompt_string = eee['clean-corrupt-pair'][prompt_type]
			end_clean_prompt_pos = eee['clean-corrupt-pair']['key_token_positions']['logit_diff_spans'][-1][-1] # take the first token of checking logits point 
			clean_prompt_string = clean_prompt_string[:end_clean_prompt_pos].strip()
			data.append(clean_prompt_string)

		pickle.dump(data, open(PATH_DATA_PROMPT_ACTIVATION, "wb"))
		if "previous_tok" not in data_prompt_path:
			if model.config.num_attention_heads !=  model.config.num_key_value_heads:
				activation_storage = torch.zeros(N_TRIALS, MODEL_CONFIG['n_layers'], MODEL_CONFIG['n_heads'], MAX_NUM_CACHED_TOK, MODEL_CONFIG['head_dim']).cpu()
			else:
				activation_storage = torch.zeros(N_TRIALS, MODEL_CONFIG['n_layers'], MODEL_CONFIG['n_heads'], MAX_NUM_CACHED_TOK, MODEL_CONFIG['resid_dim']//MODEL_CONFIG['n_heads']).cpu()
		else:
			MAX_NUM_CACHED_TOK = 10
			if model.config.num_attention_heads !=  model.config.num_key_value_heads:
				activation_storage = torch.zeros(N_TRIALS, MODEL_CONFIG['n_layers'], MODEL_CONFIG['n_heads'], MAX_NUM_CACHED_TOK, MODEL_CONFIG['head_dim']).to(model.device)
			else:
				activation_storage = torch.zeros(N_TRIALS, MODEL_CONFIG['n_layers'], MODEL_CONFIG['n_heads'], MAX_NUM_CACHED_TOK, MODEL_CONFIG['resid_dim']//MODEL_CONFIG['n_heads']).to(model.device)
		
		for idx_exp in tqdm(range(len(data))):  
			token_patching_positions = []
			d = data[idx_exp]
			
			inputs = tokenizer([d], return_tensors='pt', return_offsets_mapping=True).to(model.device) 
			print(f"[+++] {prompt_type}_prompt_string\n", data[idx_exp].split("-----")[-1]) 
			print(f'[+++] {prompt_type} context = \n', tokenizer.decode(inputs.input_ids[0][-20:])) 

			# compute positions patching
			for start_index, end_index in data_shuffle[idx_exp]['clean-corrupt-pair']['key_token_positions']['causal_spans']:
				tok_pos_range = mapping_offset_to_idx2(start_index, end_index, inputs.offset_mapping[0]) 
				for tok_patch_pos in range(tok_pos_range[0], tok_pos_range[1]):
					token_patching_positions.append(tok_patch_pos) 

			# Access Activations 
			with torch.no_grad():
				with TraceDict(model, layers=MODEL_CONFIG['attn_hook_names'], retain_input=True, retain_output=False) as activations_td:				
					model(**inputs) # batch_size x n_tokens x vocab_size, only want last token prediction

				stack_initial = torch.vstack([split_activations_by_head(activations_td[layer].input.detach().clone(), MODEL_CONFIG) for layer in MODEL_CONFIG['attn_hook_names']]).permute(0,2,1,3)
				if len(token_patching_positions) > MAX_NUM_CACHED_TOK:
					print(f"[...] errr - over cached size - increase more than {MAX_NUM_CACHED_TOK} tokens")
				for ii, tok_idx in enumerate(token_patching_positions):
					activation_storage[idx_exp][:,:,ii] = stack_initial[:,:, tok_idx].detach().clone()

			gc.collect()
			torch.cuda.empty_cache() 

		if cached:
			torch.save(activation_storage, PATH_DATA_ACTIVATION)
	
	return activation_storage

def compute_activation_mt_for_logical_reasoning (model, tokenizer, MODEL_CONFIG, data_folder, data_prompt_path, prompt_type='clean',cached=True, _batch_size=4):
	MAX_NUM_CACHED_TOK = 100
	# PATH_DATA_ACTIVATION = f'{data_folder}/mean_activations.pt'
	# PATH_DATA_PROMPT_ACTIVATION = f"{data_folder}/data_activation.pkl" 
	PATH_DATA_ACTIVATION = f'{data_folder}/{prompt_type}_activations.pt'
	PATH_DATA_PROMPT_ACTIVATION = f"{data_folder}/{prompt_type}_data_activation.pkl" 
	if cached and os.path.exists(PATH_DATA_ACTIVATION):
		activation_storage = torch.load(PATH_DATA_ACTIVATION)
		data = pickle.load(open(PATH_DATA_PROMPT_ACTIVATION, 'rb'))
	else:
		os.makedirs(data_folder, exist_ok=True)

		# Get sentence and token labels 
		data_shuffle = json.load(open(data_prompt_path))
		N_TRIALS = len(data_shuffle) 

		N_TRIALS = len(data_shuffle)
		data = []
		for eee in data_shuffle:
			clean_prompt_string = eee['clean-corrupt-pair'][prompt_type]
			end_clean_prompt_pos = eee['clean-corrupt-pair']['key_token_positions']['logit_diff_spans'][-1][-1] # take the first token of checking logits point 
			clean_prompt_string = clean_prompt_string[:end_clean_prompt_pos].strip()
			data.append(clean_prompt_string)
		pickle.dump(data, open(PATH_DATA_PROMPT_ACTIVATION, "wb"))
		if "previous_tok" not in data_prompt_path:
			if model.config.num_attention_heads !=  model.config.num_key_value_heads:
				activation_storage = torch.zeros(N_TRIALS, MODEL_CONFIG['n_layers'], MODEL_CONFIG['n_heads'], MAX_NUM_CACHED_TOK, MODEL_CONFIG['head_dim']).cpu()
			else:
				activation_storage = torch.zeros(N_TRIALS, MODEL_CONFIG['n_layers'], MODEL_CONFIG['n_heads'], MAX_NUM_CACHED_TOK, MODEL_CONFIG['resid_dim']//MODEL_CONFIG['n_heads']).cpu()
		else:
			MAX_NUM_CACHED_TOK = 10
			if model.config.num_attention_heads !=  model.config.num_key_value_heads:
				activation_storage = torch.zeros(N_TRIALS, MODEL_CONFIG['n_layers'], MODEL_CONFIG['n_heads'], MAX_NUM_CACHED_TOK, MODEL_CONFIG['head_dim']).to(model.device)
			else:
				activation_storage = torch.zeros(N_TRIALS, MODEL_CONFIG['n_layers'], MODEL_CONFIG['n_heads'], MAX_NUM_CACHED_TOK, MODEL_CONFIG['resid_dim']//MODEL_CONFIG['n_heads']).to(model.device)
		
		 
		for sample_idx in tqdm(range(0, N_TRIALS, _batch_size)):
			if prompt_type == 'clean':
				clean_prompt_key='clean'
				corrupt_prompt_key='corrupt'
			elif prompt_type == 'corrupt': 
				clean_prompt_key='corrupt' 
				corrupt_prompt_key='clean'

			clean_inputs, corrupt_inputs, full_clean_prompt_string_arr, full_corrupt_prompt_string_arr, \
				token_id_of_interest_arr, corrupt_token_id_of_interest_arr, idx_token_patching_map_arr, token_patching_positions_arr = \
			load_data_pair_clean_corrupt(data_shuffle[sample_idx: sample_idx+_batch_size], tokenizer, model.device, 
								 clean_prompt_key=clean_prompt_key, corrupt_prompt_key=corrupt_prompt_key )

			# recomputed the real value of batch size 
			batch_size = clean_inputs.input_ids.shape[0]
			 
			# Access Activations 
			with torch.no_grad():
				with TraceDict(model, layers=MODEL_CONFIG['attn_hook_names'], retain_input=True, retain_output=False) as activations_td:				
					model(**clean_inputs) # batch_size x n_tokens x vocab_size, only want last token prediction

			for i_batch in range(batch_size):
				clean_prompt_string, corrupt_prompt_string, \
						token_id_of_interest, corrupt_token_id_of_interest, idx_token_patching_map, token_patching_positions = full_clean_prompt_string_arr[i_batch], full_corrupt_prompt_string_arr[i_batch], \
							token_id_of_interest_arr[i_batch], corrupt_token_id_of_interest_arr[i_batch], idx_token_patching_map_arr[i_batch], token_patching_positions_arr[i_batch]

				stack_initial = torch.vstack([split_activations_by_head(activations_td[layer].input.detach().clone(), MODEL_CONFIG)[i_batch:i_batch+1] \
								  for layer in MODEL_CONFIG['attn_hook_names']]).permute(0,2,1,3)
				if len(token_patching_positions) > MAX_NUM_CACHED_TOK:
					print(f"[...] errr - over cached size - increase more than {MAX_NUM_CACHED_TOK} tokens")
				for ii, tok_idx in enumerate(token_patching_positions):
					activation_storage[sample_idx+i_batch][:,:,ii] = stack_initial[:,:, tok_idx].detach().clone()

			gc.collect()
			torch.cuda.empty_cache() 

		if cached:
			torch.save(activation_storage, PATH_DATA_ACTIVATION)
	
	return activation_storage
 
def compute_activation_mt_for_logical_reasoning_all_pos (model, tokenizer, MODEL_CONFIG, data_folder, data_prompt_path, prompt_type='clean',cached=True, _batch_size=4):
	MAX_NUM_CACHED_TOK = 100
	# PATH_DATA_ACTIVATION = f'{data_folder}/mean_activations.pt'
	# PATH_DATA_PROMPT_ACTIVATION = f"{data_folder}/data_activation.pkl" 
	PATH_DATA_ACTIVATION = f'{data_folder}/{prompt_type}_activations.pt'
	PATH_DATA_PROMPT_ACTIVATION = f"{data_folder}/{prompt_type}_data_activation.pkl" 
	if cached and os.path.exists(PATH_DATA_ACTIVATION):
		activation_storage = torch.load(PATH_DATA_ACTIVATION)
		data = pickle.load(open(PATH_DATA_PROMPT_ACTIVATION, 'rb'))
	else:
		os.makedirs(data_folder, exist_ok=True)

		# Get sentence and token labels 
		data_shuffle = json.load(open(data_prompt_path))
		N_TRIALS = len(data_shuffle) 

		N_TRIALS = len(data_shuffle)
		data = []
		for eee in data_shuffle:
			clean_prompt_string = eee['clean-corrupt-pair'][prompt_type]
			end_clean_prompt_pos = eee['clean-corrupt-pair']['key_token_positions']['logit_diff_spans'][-1][-1] # take the first token of checking logits point 
			clean_prompt_string = clean_prompt_string[:end_clean_prompt_pos].strip()
			data.append(clean_prompt_string)
		pickle.dump(data, open(PATH_DATA_PROMPT_ACTIVATION, "wb"))
		activation_storage = []
		 
		 
		for sample_idx in tqdm(range(0, N_TRIALS, _batch_size)):
			if prompt_type == 'clean':
				clean_prompt_key='clean'
				corrupt_prompt_key='corrupt'
			elif prompt_type == 'corrupt': 
				clean_prompt_key='corrupt' 
				corrupt_prompt_key='clean'

			clean_inputs, corrupt_inputs, full_clean_prompt_string_arr, full_corrupt_prompt_string_arr, \
				token_id_of_interest_arr, corrupt_token_id_of_interest_arr, idx_token_patching_map_arr, token_patching_positions_arr = \
			load_data_pair_clean_corrupt(data_shuffle[sample_idx: sample_idx+_batch_size], tokenizer, model.device, 
								 clean_prompt_key=clean_prompt_key, corrupt_prompt_key=corrupt_prompt_key )

			# recomputed the real value of batch size 
			batch_size = clean_inputs.input_ids.shape[0]
			# Access Activations 
			with torch.no_grad():
				with TraceDict(model, layers=MODEL_CONFIG['attn_hook_names'], retain_input=True, retain_output=False) as activations_td:				
					model(**clean_inputs) # batch_size x n_tokens x vocab_size, only want last token prediction

			activation_storage_one_batch = [activations_td[layer].input.detach().cpu().clone()  for layer in MODEL_CONFIG['attn_hook_names']] 
			activation_storage_one_batch = torch.stack(activation_storage_one_batch) # layer x batch x seq x (head * dim) 
			for i in range(batch_size):
				activation_storage.append(activation_storage_one_batch[:, i, :, :]) # batch x layer x seq[~] x (head * dim) 

			gc.collect()
			torch.cuda.empty_cache() 
		if cached:
			torch.save(activation_storage, PATH_DATA_ACTIVATION)
	
	return activation_storage
 
def compute_activation_mt_with_emitter_patched_heads(model, tokenizer, MODEL_CONFIG, patched_activations, 
													  data_folder, data_prompt_path, 
													  patching_prompt_type,
													  inspectted_pair_heads,
													  args,
													  frozen_activations=None):
	activation_storage = {}
	data_shuffle = None
	PATH_DATA_ACTIVATION = f'{data_folder}/mean_activations.pt'
	if  os.path.exists(PATH_DATA_ACTIVATION):
		activation_storage = torch.load(PATH_DATA_ACTIVATION)
		if not args.detail_scan:
			return activation_storage
 
	if True:
		os.makedirs(data_folder, exist_ok=True)

		# Get sentence and token labels 
		data_shuffle = json.load(open(data_prompt_path))
		N_TRIALS = len(data_shuffle)
		_batch_size =  args.bsz
		activation_storage = {}
		# for idx_exp, eee in enumerate(tqdm(data_shuffle)):
		for idx_exp in tqdm(range(0, N_TRIALS,_batch_size)):  

			clean_inputs, corrupt_inputs, full_clean_prompt_string_arr, full_corrupt_prompt_string_arr, \
					token_id_of_interest_arr, corrupt_token_id_of_interest_arr, idx_token_patching_map_arr, token_patching_positions_arr = \
				load_data_pair_clean_corrupt(data_shuffle[idx_exp: idx_exp+_batch_size], tokenizer, model.device, 
									clean_prompt_key=patching_prompt_type, 
									corrupt_prompt_key='corrupt',
									patching_including_corrupt_prev_tok = args.patching_including_corrupt_prev_tok) 
			batch_size = clean_inputs.input_ids.shape[0]
			 
			# For every layer, head, token combination perform the replacement & track the change in meaningful tokens
			for (src_layer, src_head), list_target_heads in inspectted_pair_heads.items():
				 
				# => positions do cached activations  (target heads)
				head_hook_layer = [MODEL_CONFIG['attn_hook_names'][l]for l in range(MODEL_CONFIG['n_layers'])]
					# [MODEL_CONFIG['attn_hook_names'][src_layer]] + \
					# [MODEL_CONFIG['attn_hook_names'][tgt_layer] for (tgt_layer, _) in list_target_heads]

				# prepare for batch inference 
				# => positions do activation patching (source heads)
				intervention_locations_arr = [ ]  
				for _token_patching_positions in token_patching_positions_arr:
					intervention_locations = [(src_layer, src_head, token_n) for token_n in _token_patching_positions]
					intervention_locations_arr.append(intervention_locations)

				if args.frozen_itermediate_heads:
					intervention_fn = replace_activation_w_two_activations(layer_head_token_pairs=intervention_locations_arr, 
												activations=patched_activations[idx_exp:idx_exp+batch_size], 
												frozen_activations=frozen_activations[idx_exp:idx_exp+batch_size], 
													model=model, model_config=MODEL_CONFIG,
													batched_input=True, 
													idx_map=idx_token_patching_map_arr, 
													last_token_only=False)
				else:
					intervention_fn = replace_activation_w_avg(layer_head_token_pairs=intervention_locations_arr, 
												activations=patched_activations[idx_exp:idx_exp+batch_size], 
													model=model, model_config=MODEL_CONFIG,
													batched_input=True, 
													idx_map=idx_token_patching_map_arr, 
													last_token_only=False)

				# Access Activations 
				with torch.no_grad():
					with TraceDict(model, layers=head_hook_layer, edit_output=intervention_fn,  retain_input=True) as activations_td:				
						model(**clean_inputs) # batch_size x n_tokens x vocab_size, only want last token prediction

				# cached batch output 
				for i_batch, token_patching_positions in enumerate(token_patching_positions_arr):
					for (tgt_layer, tgt_head) in list_target_heads:
					
						stack_initial = torch.vstack([
							split_activations_by_head(
								activations_td[MODEL_CONFIG['attn_hook_names'][tgt_layer]].input.detach().clone(), MODEL_CONFIG
								)]).permute(0,2,1,3)
						
						# cache all path activation position 
						for ii, tok_idx in enumerate(token_patching_positions):
							activation_storage[(idx_exp+i_batch, (src_layer, src_head), (tgt_layer, tgt_head), tok_idx)] = \
								stack_initial[i_batch, tgt_head, tok_idx].detach().clone() 

			gc.collect()
			torch.cuda.empty_cache() 

	torch.save(activation_storage, PATH_DATA_ACTIVATION)
	if data_shuffle is not None:
		pickle.dump(data_shuffle, open(f"{PATH_DATA_ACTIVATION.replace('.pt', '')+'.pkl'}", "wb") )
	
	return activation_storage


def cache_values(full_clean_prompt_string_arr, 
				 full_corrupt_prompt_string_arr, 
				 token_id_of_interest_arr, 
				 corrupt_token_id_of_interest_arr, 
				 idx_token_patching_map_arr, 
				 token_patching_positions_arr,
				 i_batch,
				 sample_idx,
				 clean_inputs,
				 clean_output,
				 clean_probs,
				 corrupt_inputs,
				 corrupt_output,
				 corrupt_probs, 
				 tokenizer):
	logits_results = {}
	clean_prompt_string, corrupt_prompt_string, \
				token_id_of_interest, corrupt_token_id_of_interest, idx_token_patching_map, token_patching_positions = full_clean_prompt_string_arr[i_batch], full_corrupt_prompt_string_arr[i_batch], \
					token_id_of_interest_arr[i_batch], corrupt_token_id_of_interest_arr[i_batch], idx_token_patching_map_arr[i_batch], token_patching_positions_arr[i_batch]
	
	print(f"[+++] clean_prompt_string\n{clean_prompt_string.split('-----')[-1]}")
	print(f"[+++] corrupt_prompt_string\n{corrupt_prompt_string.split('-----')[-1]}")
	lens = corrupt_inputs['attention_mask'].sum(dim=1)
	print(f'[+++] corrupt context = \n{tokenizer.decode(corrupt_inputs.input_ids[i_batch][lens[i_batch]-20:lens[i_batch]])}')
	print(f'[+++] clean_token = `{tokenizer.decode(token_id_of_interest)}`: {token_id_of_interest}')
	print(f'[+++] corrupt_token = `{tokenizer.decode(corrupt_token_id_of_interest)}`: {corrupt_token_id_of_interest}')

	p_t_corrupt = corrupt_probs[i_batch].index_select(0, token_id_of_interest).detach().clone()
	p_t_clean = clean_probs[i_batch].index_select(0, token_id_of_interest).detach().clone()
	p_c_corrupt = corrupt_probs[i_batch].index_select(0, corrupt_token_id_of_interest).detach().clone()
	p_c_clean = clean_probs[i_batch].index_select(0, corrupt_token_id_of_interest).detach().clone()
	print(f"[+++] p(clean_token | corrupt_prompt) = {p_t_corrupt}")
	print(f"[+++] p(corrupt_token | corrupt_prompt) = {p_c_corrupt}")
	print(f"[+++] p(next_tokens | corrupt_prompt) = {decode_to_vocab(corrupt_output[i_batch].unsqueeze(dim=0), tokenizer, k=5)}")

	print(f"[+++] p(clean_token | clean_prompt) = {p_t_clean}")
	print(f"[+++] p(corrupt_token | clean_prompt) = {p_c_clean}")


	t_corrupt = corrupt_output[i_batch].index_select(0, token_id_of_interest).detach().clone()
	t_clean = clean_output[i_batch].index_select(0, token_id_of_interest).detach().clone()
	c_corrupt = corrupt_output[i_batch].index_select(0, corrupt_token_id_of_interest).detach().clone()
	c_clean = clean_output[i_batch].index_select(0, corrupt_token_id_of_interest).detach().clone()

	print(f"[+++] idx_token_patching_map = {idx_token_patching_map}")
	logits_results[f"run_{sample_idx+i_batch}"] = {
		'sample_idx': sample_idx+i_batch,
		"target_tok_logit_in_clean": t_clean,
		"target_corrupt_tok_logit_in_clean": c_clean,
		"target_tok_prob_in_clean": p_t_clean,
		"target_corrupt_tok_prob_in_clean": p_c_clean,
		"clean_logit_diff": clean_output[i_batch].index_select(0, token_id_of_interest).detach().clone() - \
			clean_output[i_batch].index_select(0, corrupt_token_id_of_interest).detach().clone(),

		"target_tok_logit_in_corrupt": t_corrupt,
		"target_corrupt_tok_logit_in_corrupt": c_corrupt,
		"target_tok_prob_in_corrupt": p_t_corrupt,
		"target_corrupt_tok_prob_in_corrupt": p_c_corrupt,
		"corrupt_logit_diff": corrupt_output[i_batch].index_select(0, token_id_of_interest).detach().clone() - \
			corrupt_output[i_batch].index_select(0, corrupt_token_id_of_interest).detach().clone(),
		"is_weak_corrupted_sample": is_weak_corrupted_pair(t_corrupt, t_clean, c_corrupt, c_clean)
	}
	return logits_results

def compute_path_patching_score_for_logical_reasoning(model, tokenizer, MODEL_CONFIG, 
													  patched_activations, 
													  data_folder, data_prompt_path,
													  patching_prompt_type,
													  inspectted_pair_heads,
													  args):

	_batch_size = args.bsz
	data_shuffle = json.load(open(data_prompt_path))
	N_TRIALS = len(data_shuffle)
	MAX_NUM_CACHED_TOK = 100
	model.eval()

	# Get sentence and token labels
	total_logit_results = {}
	total_results = {}

	PATH_INDIRECT_MT = f'{data_folder}/indirect_effect.pt'
	if os.path.exists(PATH_INDIRECT_MT):
		total_results = torch.load(PATH_INDIRECT_MT)
		if not args.detail_scan:
			return total_results
	
	# check the result is competele or not 
	# continue run if have not finished 
	def check_is_finish():
		is_finished = True
		for idx_exp in tqdm(range(0, N_TRIALS)):  
			for (src_layer, src_head), list_target_heads in inspectted_pair_heads.items(): 
				for (tgt_layer, tgt_head) in list_target_heads:
					if (idx_exp, (src_layer, src_head), (tgt_layer, tgt_head)) not in total_results:
						is_finished = False
						print("Continue do path-patching...")
						return is_finished
		return is_finished
	is_finished = check_is_finish()
	if is_finished:
		return total_results
	else:
		os.makedirs(data_folder, exist_ok=True)

		# If the model already prepends a bos token by default, we don't want to add one
		# prepend_bos = False if MODEL_CONFIG['prepend_bos'] else True
		for sample_idx in tqdm(range(0, N_TRIALS, _batch_size)):  

			# clean_inputs, corrupt_inputs, clean_prompt_string, corrupt_prompt_string, \
			# 	token_id_of_interest, corrupt_token_id_of_interest, idx_token_patching_map, token_patching_positions = \
			clean_inputs, corrupt_inputs, full_clean_prompt_string_arr, full_corrupt_prompt_string_arr, \
					token_id_of_interest_arr, corrupt_token_id_of_interest_arr, idx_token_patching_map_arr, token_patching_positions_arr = \
				load_data_pair_clean_corrupt(data_shuffle[sample_idx: sample_idx+_batch_size], tokenizer, model.device, 
									clean_prompt_key=patching_prompt_type, 
									corrupt_prompt_key='corrupt',
									patching_including_corrupt_prev_tok = args.patching_including_corrupt_prev_tok 
									) 
			batch_lengths = clean_inputs['attention_mask'].sum(dim=1)  
			batch_size = clean_inputs.input_ids.shape[0]
			emitter_activations_arr = []
			 
			# Clean Run of Baseline:
			with torch.no_grad():
				corrupt_output = model(**corrupt_inputs).logits[torch.arange(batch_size, device=model.device),batch_lengths-1,:].detach().clone()
				corrupt_probs = torch.softmax(corrupt_output, dim=-1)

				clean_output = model(**clean_inputs).logits[torch.arange(batch_size, device=model.device),batch_lengths-1,:].detach().clone()
				clean_probs = torch.softmax(clean_output, dim=-1)
 
			# batch preparation 
			for i_batch in range(batch_size):

				clean_prompt_string, corrupt_prompt_string, \
							token_id_of_interest, corrupt_token_id_of_interest, idx_token_patching_map, token_patching_positions = full_clean_prompt_string_arr[i_batch], full_corrupt_prompt_string_arr[i_batch], \
								token_id_of_interest_arr[i_batch], corrupt_token_id_of_interest_arr[i_batch], idx_token_patching_map_arr[i_batch], token_patching_positions_arr[i_batch]
				
				total_logit_results.update(cache_values(full_clean_prompt_string_arr, 
											full_corrupt_prompt_string_arr, 
											token_id_of_interest_arr, 
											corrupt_token_id_of_interest_arr, 
											idx_token_patching_map_arr, 
											token_patching_positions_arr,
											i_batch,
											sample_idx,
											clean_inputs,
											clean_output,
											clean_probs,
											corrupt_inputs,
											corrupt_output,
											corrupt_probs,
											tokenizer))

				# For every layer, head, token combination perform the replacement & track the change in meaningful tokens
				if model.config.num_attention_heads !=  model.config.num_key_value_heads:
					emitter_activations = torch.zeros(MODEL_CONFIG['n_layers'], MODEL_CONFIG['n_heads'], MAX_NUM_CACHED_TOK, MODEL_CONFIG['head_dim'])
				else:
					emitter_activations = torch.zeros(MODEL_CONFIG['n_layers'], MODEL_CONFIG['n_heads'], MAX_NUM_CACHED_TOK, MODEL_CONFIG['resid_dim']//MODEL_CONFIG['n_heads'])
				emitter_activations = emitter_activations.to(model.device)
				emitter_activations_arr.append(emitter_activations)
			
			
			for (src_layer, src_head), list_target_heads in inspectted_pair_heads.items(): 
				for (tgt_layer, tgt_head) in list_target_heads:
					# skip if it is exist
					if (sample_idx+i_batch, (src_layer, src_head), (tgt_layer, tgt_head)) in total_results:
						continue

					# print(f"[+++] Compute for path patching = {(src_layer, src_head)} => {(tgt_layer, tgt_head)}")
					# do path patching 
					# idx_token_patching_map_arr = []
					intervention_locations_arr = []
					head_hook_layers = [MODEL_CONFIG['attn_hook_names'][tgt_layer]]


					# batch preparation 
					intervention_locations_arr = [ ]  
					ii = 0
					for i_batch, _token_patching_positions in enumerate(token_patching_positions_arr):
						intervention_locations = []
						for i_tok, token_n in enumerate(_token_patching_positions):
							intervention_locations.append((tgt_layer, tgt_head, token_n))
							emitter_activations_arr[i_batch][tgt_layer, tgt_head, i_tok] = \
								patched_activations[(sample_idx+i_batch, (src_layer, src_head), (tgt_layer, tgt_head), token_n)].to(model.device)

						intervention_locations_arr.append(intervention_locations)
						ii += 1 
						
					# path patching + forward 
					intervention_fn = replace_activation_w_avg(layer_head_token_pairs=intervention_locations_arr, 
												activations=emitter_activations_arr, 
												model=model, model_config=MODEL_CONFIG,
												batched_input=True, 
												idx_map=idx_token_patching_map_arr, 
												last_token_only=False)
					
					with torch.no_grad():
						with TraceDict(model, layers=head_hook_layers, edit_output=intervention_fn) as td:				
							intervence_output = model(**clean_inputs).logits[torch.arange(batch_size, device=model.device),batch_lengths-1,:].detach() # batch_size x n_tokens x vocab_size, only want last token prediction
							intervention_probs = torch.softmax(intervence_output, dim=-1).to(model.device) # convert to probability distribution
					
					# saving intevened results 
					for i_batch in range(batch_size):
						# TRACK probs of tokens of interest

						_, _, token_id_of_interest, corrupt_token_id_of_interest, idx_token_patching_map, token_patching_positions = full_clean_prompt_string_arr[i_batch], full_corrupt_prompt_string_arr[i_batch], \
										token_id_of_interest_arr[i_batch], corrupt_token_id_of_interest_arr[i_batch], idx_token_patching_map_arr[i_batch], token_patching_positions_arr[i_batch]

						total_results[(sample_idx+i_batch, (src_layer, src_head), (tgt_layer, tgt_head))] = \
							(clean_probs-intervention_probs)[i_batch].index_select(0, token_id_of_interest).squeeze().detach().clone().item() 
						
						total_logit_results[(sample_idx+i_batch, (src_layer, src_head), (tgt_layer, tgt_head))] =  {
							'meta_info': (sample_idx+i_batch, (src_layer, src_head), (tgt_layer, tgt_head)),
							"target_tok_prob_in_patched": intervention_probs[i_batch].index_select(0, token_id_of_interest).detach().clone(),
							"target_corrupt_tok_prob_in_patched": intervention_probs[i_batch].index_select(0, corrupt_token_id_of_interest).detach().clone(),

							"target_tok_logit_in_patched": intervence_output[i_batch].index_select(0, token_id_of_interest).detach().clone(),
							"target_corrupt_tok_logit_in_patched": intervence_output[i_batch].index_select(0, corrupt_token_id_of_interest).detach().clone(),

							'clean_logit': clean_output[i_batch].index_select(0, token_id_of_interest).squeeze().detach().clone().item(),
							'intervention_logit': intervence_output[i_batch].index_select(0, token_id_of_interest).squeeze().detach().clone().item(),
						} 
  

					del td
					del intervention_probs, intervence_output
					gc.collect()
					torch.cuda.empty_cache() 
			if sample_idx+i_batch % 20==19:
				print("torch.save(indirect_effect,  PATH_INDIRECT_MT) - idx-exp: ",sample_idx+i_batch)
				torch.save(total_results, PATH_INDIRECT_MT)
				torch.save(total_logit_results, PATH_INDIRECT_MT.replace(".pt", "")+"_logit.pt")
		print("torch.save(indirect_effect,  PATH_INDIRECT_MT) - idx-exp: ",sample_idx+i_batch)
		torch.save(total_results, PATH_INDIRECT_MT)
		torch.save(total_logit_results, PATH_INDIRECT_MT.replace(".pt", "")+"_logit.pt")
		reshape_indirect_path_mt_logits(PATH_INDIRECT_MT.replace(".pt", "")+"_logit.pt")
		
		pickle.dump(data_shuffle, open(f"{PATH_INDIRECT_MT.replace('.pt', '')+'.pkl'}", "wb") )
	return total_results

def compute_function_vector(mean_activations, indirect_effect, model, model_config, n_top_heads = 10, token_class_idx=-1, reverse_rule=False):
	"""
		Computes a "function vector" vector that communicates the task observed in ICL examples used for downstream intervention.
		
		Parameters:
		mean_activations: tensor of size (Layers, Heads, Tokens, head_dim) containing the average activation of each head for a particular task
		indirect_effect: tensor of size (N, Layers, Heads, class(optional)) containing the indirect_effect of each head across N trials
		model: huggingface model being used
		model_config: contains model config information (n layers, n heads, etc.)
		n_top_heads: The number of heads to use when computing the summed function vector
		token_class_idx: int indicating which token class to use, -1 is default for last token computations

		Returns:
		function_vector: vector representing the communication of a particular task
		top_heads: list of the top influential heads represented as tuples [(L,H,S), ...], (L=Layer, H=Head, S=Avg. Indirect Effect Score)		 
	"""
	model_resid_dim = model_config['resid_dim']
	model_n_heads = model_config['n_heads']
	model_head_dim = model_config['head_dim'] # model_resid_dim//model_n_heads
	device = model.device

	li_dims = len(indirect_effect.shape)
	
	if li_dims == 3 and token_class_idx == -1:
		mean_indirect_effect = indirect_effect.mean(dim=0)
	else:
		assert(li_dims == 4)
		mean_indirect_effect = indirect_effect[:,:,:,token_class_idx].mean(dim=0) # Subset to token class of interest

	# Compute Top Influential Heads (L,H)
	h_shape = mean_indirect_effect.shape 
	topk_vals, topk_inds  = torch.topk(mean_indirect_effect.view(-1), k=n_top_heads, largest=not reverse_rule)
	top_lh = list(zip(*np.unravel_index(topk_inds, h_shape), [round(x.item(),4) for x in topk_vals]))
	top_heads = top_lh[:n_top_heads]
	top_heads = [[int(e[0]), int(e[1]), float(e[2])] for e in top_heads]
	print(top_heads)

	# Compute Function Vector as sum of influential heads
	function_vector = torch.zeros((1,1,model_resid_dim)).to(device)
	T = token_class_idx # Intervention & values taken from last token

	for L,H,_ in top_heads:
		x_dim = model_resid_dim
		if 'gpt2-xl' in model_config['name_or_path']:
			out_proj = model.transformer.h[L].attn.c_proj
		elif 'gpt-j' in model_config['name_or_path']:
			out_proj = model.transformer.h[L].attn.out_proj
		elif 'llama' in model_config['name_or_path'] or 'gemma' in model_config['name_or_path'] or 'olmo' in model_config['name_or_path'].lower():
			out_proj = model.model.layers[L].self_attn.o_proj
		elif 'gpt-neox' in model_config['name_or_path'] or 'pythia' in model_config['name_or_path']:
			out_proj = model.gpt_neox.layers[L].attention.dense
		elif 'qwen' in model_config['name_or_path'].lower() or 'pythia' in model_config['name_or_path'].lower():
			out_proj = model.model.layers[L].self_attn.o_proj
			if model_resid_dim == out_proj.in_features:
				x_dim = model_resid_dim
			else:
				x_dim = out_proj.in_features

		x = torch.zeros(x_dim) 
		x[H*model_head_dim:(H+1)*model_head_dim] = mean_activations[L,H, T] # mean_activations[L,H, T]
		d_out = out_proj(x.reshape(1,1,x_dim).to(device).to(model.dtype))

		function_vector += d_out
	function_vector = function_vector.to(model.dtype)
	function_vector = function_vector.reshape(1, model_resid_dim)

	return function_vector, top_heads
 
def function_F(input_ids, global_signals):
	# global_signals['applying_intervention'] = True
	pass
 
def plot_logits_comparison(logits_dict, connect_word_size=1):
	"""
	logits_dict format:
	{
		's_base_logits': [[token, logit, token_id], ...],
		's_delhead_logits': [[token, logit, token_id], ...]
	}
	"""
	viz_tokens =[]
	tmp_tok = ''
	for setting_name, values in logits_dict.items():
		for pos, (token, logit, token_id) in enumerate(values):
			tmp_tok = tmp_tok+token
			if connect_word_size > 0 : 
				if pos%connect_word_size == 0:
					viz_tokens.append(tmp_tok)
					tmp_tok = ''
				else:
					viz_tokens.append('')
			else:
				viz_tokens.append(token)
		break 

	rows = []
	for setting_name, values in logits_dict.items():
		for pos, (token, logit, token_id) in enumerate(values):
			rows.append({
				"position": pos,
				"token": viz_tokens[pos],
				"token_raw": token,
				"logit": logit,
				"setting": setting_name
			})

	df = pd.DataFrame(rows)

	plt.figure(figsize=(15, 3.5))

	sns.lineplot(
		data=df,
		x="position",
		y="logit",
		hue="setting",
		marker="o"
	)

	# Add dashed horizontal line at 0.5
	plt.axhline(
		y=0.5,
		linestyle="--",
		linewidth=1.5
	)

	# show token string on x-axis
	plt.xticks(
		ticks=df["position"].unique(),
		labels=viz_tokens, #df[df["setting"] == list(logits_dict.keys())[0]]["token"],
		rotation=90
	)

	plt.xlabel("Token")
	plt.ylabel("Logit")
	plt.title("Logit Comparison Between Settings")
	plt.tight_layout()
	plt.show()

def reasoning_token_type(target_tok, target_tok_pos, tokens):
	"""
	Classify token using BOTH content and position.
	"""

	full_str = "".join(tokens)

	# Build character offsets for each token
	char_offsets = []
	current = 0
	for tok in tokens:
		start = current
		end = current + len(tok)
		char_offsets.append((start, end))
		current = end

	tok_start, tok_end = char_offsets[target_tok_pos]

	# -------- Extract spans --------

	spans = {}
	
	# KB source spans (multiple occurrences)
	for kb_match in re.finditer(r"KB\[(.*?\])", full_str):
		kb_start = kb_match.start(1)
		kb_end = kb_match.end(1)
		spans[(kb_start, kb_end)] = "source_infer_token"

		# for m in re.finditer(r"['\"](.*?)['\"]", full_str[kb_start:kb_end]):
		# 	fact_start = kb_start + m.start(1)
		# 	fact_end = kb_start + m.end(1)
		# 	spans[(fact_start, fact_end)] = "source_infer_token"
			 

	#Rule ID span
	for rule_match in re.finditer(r"Rule(\d+)", full_str):
		id_start = rule_match.start(1)
		id_end = rule_match.end(1)
		spans[(id_start, id_end)] = "rule_id" 

	# Target inference span
	for target_match in re.finditer(r"`(.*?)`", full_str):
		t_start = target_match.start(1)
		t_end = target_match.end(1)
		spans[(t_start, t_end)] = "target_infer_token" 
		
	# CASE 2: # KB = {K, M}
	for brace_match in re.finditer(r"\{(.*?)\}", full_str):
		brace_start = brace_match.start(1)
		brace_end = brace_match.end(1)
		spans[(brace_start, brace_end)] = "fact_in_kb"
 
		# for m in re.finditer(r"[A-Za-z]", full_str[brace_start:brace_end]):
		# 	fact_start = brace_start + m.start()
		# 	fact_end = brace_start + m.end()
		# 	spans[(fact_start, fact_end)] = "fact_in_kb"
			 

	# -------- Check position overlap --------
	for (start, end), label in spans.items():
		if tok_start <= end and tok_end >= start:
			if label == "fact_in_kb" and ("," in target_tok or "}"==target_tok.strip()):
				return "go_next_fact_in_kb"

			# if label == "source_infer_token" and "]" in target_tok:
			# 	return "end_source_infer_token"
			if label == "source_infer_token" and ("," in target_tok or "]" in target_tok):
				return "go_next_source_infer_token"
			
			return label

	# -------- Syntax detection --------
	if target_tok.strip() in ["=>", "F", "KB", "(", ")", "[", "]","}","{", ",", "`", "'", '"', '(K', "#", "=", "'],", '`\n',"['", " Rule"]:
		return "syntax_token"

	if target_tok == "Rule":
		return "syntax_token"
	
	if "Validate" in target_tok  and ">" in tokens[target_tok_pos-1]:
		return "validate_token"

	# if re.fullmatch(r"\d+", target_tok):
	#     return "number"

	return "unknown"


def map_token_type_to_probs_in_sample(sample_id, base_predictions, del_head_predictions, sample_pos=1, show_plot=False):
	s_base_logits = base_predictions[sample_id]
	s_delhead_logits = del_head_predictions[sample_id]

	fs_sample_positions = []
	start_pos = -1
	n_last_tok = min(len(s_delhead_logits['generated_output']), len(s_base_logits['generated_output']))
	s_delhead_logits['generated_output'] = s_delhead_logits['generated_output'][-n_last_tok:]
	s_base_logits['generated_output'] = s_base_logits['generated_output'][-n_last_tok:]
	for tk1, tk2 in zip(s_delhead_logits['generated_output'], s_base_logits['generated_output']):
		if tk1[0] != tk2[0]:
			print(f"Error: please check idx={sample_id}")
			return []
	
	for pos, (tok, logit, tok_id) in enumerate(s_delhead_logits['generated_output'][:]):
		if "Answer" in tok:
			start_pos = pos
		if  "----" in tok:
			end_pos = pos
			if start_pos != -1:
				fs_sample_positions.append([start_pos, end_pos])

			# reset
			start_pos = -1
	if start_pos!= -1:
		fs_sample_positions.append([start_pos, len(s_delhead_logits['generated_output'])])

	for start_pos, end_pos in fs_sample_positions[-sample_pos:][:1]:
		list_toks = [e[0] for e in s_base_logits['generated_output'][start_pos: end_pos]]
		list_tok_types = [reasoning_token_type(tok, tok_idx, list_toks)  for tok_idx, tok in enumerate(list_toks)]
		logit_diffs = [
			(s_delhead_logits['generated_output'][start_pos: end_pos][tok_idx][1] - s_base_logits['generated_output'][start_pos: end_pos][tok_idx][1], 
			s_base_logits['generated_output'][start_pos: end_pos][tok_idx][1],
			tok
			)  \
			for tok_idx, tok in enumerate(list_toks)]
		if show_plot:
			plot_logits_comparison({'base': s_base_logits['generated_output'][start_pos: end_pos], 
									'del-head': s_delhead_logits['generated_output'][start_pos: end_pos]}, connect_word_size=1)
	return list(zip(logit_diffs, list_tok_types))

def load_indirect_affect_score(all_runs, base_probs, cached_file=None):
	if cached_file is None:
		cached_file = f'{"/".join(all_runs[0].split("/")[:-1])}/df_stats_all_heads.csv'
	if os.path.exists(cached_file):
		print(f"- load from cached file: {cached_file}")
		df_stats_all_heads = pd.read_csv(cached_file)
	else: 

		df_stats_all_heads = {'token_type': [],
					'diff_value': [],
					'base_logits': [],
					'sample_idx': [],
					"head_index": [],
					"layer_index": [],
					"head_pos": [],
					"sample_pos": [],
					}
		for file_path in tqdm(all_runs):
			try:
				delhead_logits = json.load(open(file_path))
				if delhead_logits == {}:
					print("- file empty", file_path)
					continue
			except:
				print("err load file", file_path)
				continue

			base_probs['detail_prediction'] = base_probs['detail_prediction'][:len(delhead_logits['detail_prediction'])]
			for idx in range(len(base_probs['detail_prediction'])):
				for sample_pos in range(1, 6):
					clean_prob = [e for e in map_token_type_to_probs_in_sample(idx, base_probs['detail_prediction'], delhead_logits['detail_prediction'], sample_pos=(sample_pos+1)*-1) \
							if (abs(e[0][0]) > 0.1 or  (e[0][1]+e[0][0] < 0.8)  or e[0][1] < 0.8) \
								and e[0][2] != "."]
					for e in clean_prob:
						df_stats_all_heads['token_type'].append(e[1])
						df_stats_all_heads['diff_value'].append(e[0][0])
						df_stats_all_heads['base_logits'].append(e[0][1])
						df_stats_all_heads['sample_idx'].append(idx)
						df_stats_all_heads['sample_pos'].append(sample_pos)
						df_stats_all_heads['head_index'].append(int(delhead_logits['config']['disable_head_idx'].split("-")[-1]))
						df_stats_all_heads['layer_index'].append(int(delhead_logits['config']['disable_head_idx'].split("-")[0]))
						df_stats_all_heads['head_pos'].append(delhead_logits['config']['disable_head_idx'] )
		df_stats_all_heads = pd.DataFrame(data=df_stats_all_heads) 
		# df_stats["token_type"] = pd.Categorical(df_stats["token_type"], categories=df_stats["token_type"].value_counts().index, ordered=True) 
		len(df_stats_all_heads)
		df_stats_all_heads.to_csv(cached_file)
	return df_stats_all_heads


def draw_attn_aie(model_name, token_types, 
				cells_to_highlights, heatmap_datas, file_id, 
				output_folder="./data/D_pair_symbv1/img/"):
	model_name_id = model_name.split("/")[-1]

	# Load only the configuration
	sns.set(style="white")
	filter_data = [(token_type, heatmap_data, cells_to_highlight) for i, (token_type, heatmap_data, cells_to_highlight) in enumerate(zip(token_types, heatmap_datas, cells_to_highlights)) if heatmap_data is not None]

	n_types = len(token_types)

	# Grid size  
	n_cols = len(heatmap_datas)
	n_rows = math.ceil(n_types / n_cols)
	fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5*n_cols, 3.5*n_rows))
	 
	if n_rows == 1:
		axes = [axes]
	axes = [ax for row in axes for ax in (row if isinstance(row, (list, tuple, np.ndarray)) else [row])]


	i = None
	for i, (token_type, heatmap_data, cells_to_highlight) in enumerate(filter_data): 
		ax = axes[i]
		if heatmap_data is None:
			ax.axis("off") 
			continue 

		max_val = heatmap_data.flatten().topk(1).values[0]
		min_val = heatmap_data.flatten().min()
		median_val = heatmap_data.flatten().median()
 
		sns.heatmap(
			heatmap_data,
			ax=ax,
			cmap="coolwarm_r",   # contrast  
			# norm=norm,
			# center=0 if min_val < 0 else median_val,
			center=median_val,
			# vmin=vmin,
			vmax=max_val,
			cbar= True,  # only show 1 colorbar
			square=True
		)
		
		if i == 0:
			ax.set_ylabel("Layer index", fontweight='bold')
		if i > 0:
			ax.set_yticklabels([])
		ax.set_xlabel("Head index", fontweight='bold')
		ax.set_title(f'{token_type}\n{model_name_id}', fontweight='bold', pad=2)
		# ax.set_xticklabels(viz_tokens, rotation=90, ha='center')

		# # Add grid for better readability (subtle)
		# ax.grid(True, alpha=0.3, linestyle=':', linewidth=0.5)
		# ax.set_axisbelow(True)

		plt.tight_layout(pad=5) 

		for v, (row, col) in cells_to_highlight:
			ax.add_patch(Rectangle((col, row), 1, 1, fill=False, edgecolor='green', lw=1.5 ))
		

	# Hide unused subplots
	if i is not None:
		for j in range(i+1, len(axes)):
			axes[j].axis("off")

	plt.tight_layout()
	plt.savefig(f"{output_folder}/{model_name_id}_{file_id}_aie_dist.pdf", bbox_inches='tight')
	print(f"{output_folder}/{model_name_id}_{file_id}_aie_dist.pdf")
	plt.show()

def keep_top_k_circuit(data, k=10):
	filtered = {}
	
	for attr_type, connections in data.items():
		# Flatten all edges into a list of (from_node, to_node, weight)
		edges = [
			(from_node, to_node, weight)
			for from_node, targets in connections.items()
			for to_node, weight in targets.items()
		]
		
		# Sort by descending weight and keep the top k
		top_edges = sorted(edges, key=lambda x: x[2], reverse=True)[:k]
		
		# Rebuild the dict structure
		filtered[attr_type] = {}
		for from_node, to_node, weight in top_edges:
			if from_node not in filtered[attr_type]:
				filtered[attr_type][from_node] = {}
			filtered[attr_type][from_node][to_node] = weight
	
	return filtered
 
def get_head_role_and_color(roles, top_k, model_id, path_activation_folder, file_pattern):
	color_heads = []
	for corrupt_id in roles: #   'fact_derivation', 'rule_selection',  , premise_selection 'premise_selection_termination_reverse', 'premise_selection_termination' , 'fact_derivation', 

		indirect_path2 = f'{path_activation_folder}/patch_{model_id}_{corrupt_id}/{file_pattern}'
		get_indirect_mt_fn = get_indirect_mt_logits if (file_pattern.endswith("logit.pt") or file_pattern.endswith("logits.pt")) else get_indirect_mt
		if os.path.exists(indirect_path2):
			_, _, top_heads2 = get_indirect_mt_fn(indirect_path2, topk=top_k)
		else:
			top_heads2 = []

		indirect_path = f'{path_activation_folder}/patch_{model_id}_previous_tok_{corrupt_id}/{file_pattern}'
		synonym_indirect_effect, indirect_folder, top_heads = get_indirect_mt_fn(indirect_path, topk=top_k)


		indirect_folder = "/".join(indirect_path.split("/")[:-1])
		corrupt_id_clean = corrupt_id.replace("rule_selection_id1num", "rule_selection") .replace("traveling_alg_reverse", "traversal_alg") 
		top_heads = [(e[1][0], e[1][1], {'premise_selection': 1.3, 
		                                 'rule_selection': 1.15, 
		                                 'rs_caused_by_ps': 1.20, 
										 'traversal_alg': 1.15, 
										 'premise_selection_termination': 0.85, 
										'premise_selection_termination_reverse': 1.1,
										'fact_derivation': 0.5, 
										'traversal_alg': 0.5,
										'traversal_alg_addreplacement':0.5
										}[corrupt_id_clean],
			{'premise_selection':'red', 'premise_selection_termination': "black",  'premise_selection_termination_reverse': "blue",  
			'rule_selection':'purple', 
			'rs_caused_by_ps':'green', 
			'fact_derivation':'teal', 
			'traversal_alg': 'lime',
			'traversal_alg_addreplacement': 'lime',
			}[corrupt_id_clean], f'Act.Patch. {corrupt_id_clean}' ) for e in top_heads] \
				\
			+ [(e[1][0], e[1][1], {'premise_selection': 0.7, 
			                       'rule_selection': 0.55,
			                       'rs_caused_by_ps': 0.6,
									'traversal_alg': 0.55,
									'premise_selection_termination': 0.4,
							'premise_selection_termination_reverse': 0.7, 
							'fact_derivation': 0.4, 
							'traversal_alg': 0.5,
							'traversal_alg_addreplacement': 0.5,
							}[corrupt_id_clean],
			{'premise_selection':'pink','premise_selection_termination': "grey",   'premise_selection_termination_reverse': "purple", 
			'rule_selection':'purple', 
			'rs_caused_by_ps':'yellow', 
			'fact_derivation':'cyan', 
			'traversal_alg': 'deeppink', 
				'traversal_alg': 'lime',
				'traversal_alg_addreplacement': 'lime',
				}[corrupt_id_clean] , f'Act.Patch. Causal {corrupt_id_clean}') for e in top_heads2]


		color_heads += top_heads
	return color_heads

def viz_circuit(model_name, top_k, top_k_circuit, circuit_roles, ax, activation_patching_folder, path_patching_folder, 
				ap_file_pattern,
				pp_file_pattern,
				all_roles=["traversal_alg", 'premise_selection', 'premise_selection_termination',  'rule_selection'], 
				circuit=None,
				is_sub_pic=False,
				cus_legend_pos=None):

	model_id = model_name.split("/")[-1]
	if circuit is None:
		# get circuit if None 
		print(circuit_roles)
		all_path_files = []
		for r in circuit_roles:
			all_path_files += list(glob.glob(f'{path_patching_folder}/{model_id}*{r}/path-patching/{pp_file_pattern}'))
			print(all_path_files)
		
		score_by_logit_diff = True if 'logit' in pp_file_pattern else False
		circuit = get_circuit(all_path_files, strong_flow_threshold=0.000,
		                      score_by_logit_diff=score_by_logit_diff, 
							  load_cached_tensor=score_by_logit_diff)
		circuit = keep_top_k_circuit(circuit, k=top_k_circuit)


	# head_role_by_ap, heads_role_by_prev_tok, heads_role_by_causal_span = get_head_roles(model_name=model_name, topk=top_k, roles=roles)
	# print(len(head_role_by_ap), head_role_by_ap)

	color_heads = get_head_role_and_color(roles=all_roles, top_k=top_k, model_id=model_id,
									   path_activation_folder=activation_patching_folder,
									   file_pattern=ap_file_pattern) 
	selected_color_heads = [(e[0], e[1]) for e in color_heads]
 
	def custom_role_to_shape(role):
		if 'causal' in role.lower() or 'read' in role.lower():
			return "o"
		else:
			return "s"
		

	def mapping_color_(color):
		return {"grey": "black",
				"yellow": "green",
				"pink": "red",
				"lime": "blue"
				}.get(color, color)
	
	fix_idx_legend_elements = ['Read Fact', 'Read Rule Condition', 'Read Selected Premise (SP)', 'Read Rule Content (RC)', "Read Traversal Alg. Few-shots",
	                            'Select Premise', 'Match Rule Condition', 'Select Rule Triggered by SP', 'Select Rule Triggered by RC',   'Favor Traversal Alg.', ]

	def mapping_name_(name):
		return mapping_to_official_role_name(name, add_denotation=True)
	
	def mapping_size_(head_roles):
		drawed_heads = {}
		adjusting_sizes = [1, 0.8, 0.6, 1.2, 1.3, 0.7,  1.4]
		new_head_roles = []
		for layer, head, angle, color, role in head_roles:
			if (layer, head) not in drawed_heads:
				drawed_heads[(layer, head)] = []
			new_angle = adjusting_sizes[len(drawed_heads[(layer, head)])]
			drawed_heads[(layer, head)].append(role)
			new_head_roles.append((layer, head, new_angle, color, role))
		return new_head_roles,drawed_heads
		
	edge_size = 1.5

	head_roles = [(e[0], e[1], e[2], mapping_color_(e[3]), mapping_name_(e[4])) for e in color_heads]
	head_roles, drawed_heads = mapping_size_(head_roles)



	# Define colors for each edge type
	edge_colors = {
		'premise_selection': '#FF6B6B',  # Red
		'premise_selection_termination': 'black', # '#4ECDC4',  # Light blue
		'rs_caused_by_ps': "green",   
		'rule_selection': "purple",  
		'traversal_alg': "blue" # "#5DE27A" 
	}

	# Convert layer-head notation to coordinates
	def parse_node(node_str):
		"""Convert '15-9' to (layer=15, head=9)"""
		layer, head = map(int, node_str.split('-'))
		return layer, head

	# Draw a straight line between two nodes
	def draw_edge(ax, from_node, to_node, color, alpha=0.7, linewidth=2):
		"""
		Draw a line from from_node to to_node.
		from_node, to_node: tuple (layer, head)
		"""
		from_layer, from_head = from_node
		to_layer, to_head = to_node
		
		# Center coordinates of each cell (heatmap cells are centered at +0.5)
		x1, y1 = from_head + 0.5, from_layer + 0.5
		x2, y2 = to_head + 0.5, to_layer + 0.5

		# ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
		#         arrowprops=dict(arrowstyle='->', color=color, 
		#                       lw=linewidth, alpha=0.8))
		
		ax.plot([x1, x2], [y1, y2], 
				color=color, 
				linewidth=linewidth, 
				alpha=alpha,
				zorder=10)  # high zorder to draw above the heatmap

	# ======================

	# Determine the size
	auto_conf = AutoConfig.from_pretrained(model_name)

	max_layer = auto_conf.num_hidden_layers
	max_head = auto_conf.num_attention_heads
	# max_layer = max([h[0] for h in head_roles]) + 1
	# max_head = max([h[1] for h in head_roles]) + 1

	# Create the base matrix (background heatmap)
	data = np.zeros((max_layer, max_head))

	# Mark the head locations
	for layer, head, weight, color, role in head_roles:
		data[layer, head] = 0.3 if len(drawed_heads[(layer, head)])  ==1 else 8

	# Set scientific plotting style
	plt.rcParams['font.family'] = 'serif'
	plt.rcParams['font.size'] = 10


	# Draw the base heatmap with a neutral colormap
	img = sns.heatmap(data, 
					cmap='seismic', 
					cbar=False,
					linewidths=1, 
					#   linecolor="#0174B2B0",
					center=0,
					square=True,
					ax=ax,
					vmin=0, 
					vmax=data.max(),
					alpha=0.3
					)


	# ================================
	# Draw edges by type
	for edge_type, connections in circuit.items():
		color = edge_colors[edge_type]
		
		for from_node_str, targets in connections.items():
			from_node = parse_node(from_node_str)
			
			for to_node_str, weight in targets.items():
				to_node = parse_node(to_node_str)
				
				min_edge = 1 if len(circuit_roles) == 1 else 1
				max_edge = 3 if len(circuit_roles) == 1 else 6
				# Or adjust the scaling formula:
				linewidth = max(min_edge, min(max_edge, weight * 100/4))  # Constrained between 1 and 5
				draw_edge(ax, from_node, to_node, color, 
						alpha=0.6, linewidth=linewidth)

	# Add legend
	legend_elements = [mpatches.Patch(facecolor=color, label=edge_type, alpha=0.8) 
					for edge_type, color in edge_colors.items()]

	ax.legend(handles=legend_elements, 
			loc='upper right', 
			frameon=True,
			fontsize=10)
	# ================================

	# Get unique roles and create a mapping for marker shapes
	unique_roles = list(set([h[4] for h in head_roles]))
	role_to_shape = {}
	# shapes = ['s', '^', 'o', 'D', 'v', 'P', '*', 'X']  # Different shapes
	shapes = ['s', 's', 's', 's', 's', 's', 's', 's']  # Different shapes


	for i, role in enumerate(unique_roles):
		role_to_shape[role] = custom_role_to_shape(role) # shapes[i % len(shapes)]

	# Dictionary for storing the color of each role
	role_to_color = {}

	# Draw rectangles with different shapes
	for layer, head, angle, color, role in reversed(head_roles):
		role_to_color[role] = color
		
		# Draw rectangle outline
		shape_type = role_to_shape[role]

		if shape_type == 's':  # Square
			rect = Rectangle((head + 0.5 - angle/2, layer + 0.5 - angle/2), 
							angle, angle, 
							fill=False, 
							edgecolor=color, 
							linewidth=edge_size)
			ax.add_patch(rect)
		elif shape_type == '^':  # Triangle pointing up
			from matplotlib.patches import Polygon
			points = np.array([
				[head + 0.5, layer + 0.5 - angle/2],  # top
				[head + 0.5 - angle/2, layer + 0.5 + angle/2],  # bottom left
				[head + 0.5 + angle/2, layer + 0.5 + angle/2]   # bottom right
			])
			triangle = Polygon(points, fill=False, edgecolor=color, linewidth=edge_size)
			ax.add_patch(triangle)
		elif shape_type == 'o':  # Circle
			from matplotlib.patches import Circle
			circle = Circle((head + 0.5, layer + 0.5), 
						angle/2, 
						fill=False, 
						edgecolor=color, 
						linewidth=edge_size)
			ax.add_patch(circle)
		elif shape_type == 'D':  # Diamond
			from matplotlib.patches import Polygon
			points = np.array([
				[head + 0.5, layer + 0.5 - angle/2],  # top
				[head + 0.5 + angle/2, layer + 0.5],  # right
				[head + 0.5, layer + 0.5 + angle/2],  # bottom
				[head + 0.5 - angle/2, layer + 0.5]   # left
			])
			diamond = Polygon(points, fill=False, edgecolor=color, linewidth=edge_size)
			ax.add_patch(diamond)
		else:  # Default to square
			rect = Rectangle((head + 0.5 - angle/2, layer + 0.5 - angle/2), 
							angle, angle, 
							fill=False, 
							edgecolor=color, 
							linewidth=edge_size)
			ax.add_patch(rect)

	# Set labels and title
	if not is_sub_pic:
		ax.set_xlabel('Head Index', fontsize=14, fontweight='bold')
		ax.set_ylabel('Layer Index', fontsize=14, fontweight='bold')
		ax.set_title(f'{model_name}', 
					fontsize=14, fontweight='bold', pad=12)
	else:
		ax.set_xlabel('',  )
		ax.set_ylabel('',)
		sub_fig_title = mapping_name_("Act.Patch. "+circuit_roles[0])
		if "Select Rule Triggered" in sub_fig_title:
			sub_fig_title = "Select Rule"
		ax.set_title(f'{sub_fig_title}', 
					fontsize=13, fontweight='bold', pad=4)

	# Create legend with shapes
	legend_elements = []
	for role in unique_roles:
		shape = role_to_shape[role]
		color = role_to_color[role]
		
		# Create the corresponding marker
		if shape == 's':
			marker = 's'
		elif shape == '^':
			marker = '^'
		elif shape == 'o':
			marker = 'o'
		elif shape == 'D':
			marker = 'D'
		else:
			marker = 's'
		
 
		legend_elements.append(
			plt.Line2D([0], [0], 
					marker=marker, 
					color='w',
					markerfacecolor='none',
					markeredgecolor=color,
					markersize=12,
					markeredgewidth=edge_size,
					label=role.replace('Act.Patch. ', ''))
			)

	legend_elements.sort(key= lambda x: f"{fix_idx_legend_elements.index(x._label)}" + x._label)
 
	ax.legend(handles=legend_elements, 
			loc='upper right', 
			# bbox_to_anchor=(1.25, 1.0), 
			bbox_to_anchor=(1.04, 1.03) if cus_legend_pos is None else cus_legend_pos,
			fontsize=11,
			frameon=True,
			fancybox=False,
			edgecolor='black',
			title='Head Roles',
			ncol=2,
			title_fontsize=12)

	if is_sub_pic:
		ax.legend(handles=legend_elements).set_visible(False)
	print(circuit)

	# Adjust ticks
	if is_sub_pic:
		run_stick = 4
	else:
		run_stick = 2
	ax.set_xticks(np.arange(0, max_head, run_stick) + 0.5)
	ax.set_xticklabels(np.arange(0, max_head, run_stick))
	ax.set_yticks(np.arange(0, max_layer,run_stick) + 0.5)
	ax.set_yticklabels(np.arange(0, max_layer,run_stick))

	# Add minor ticks for readability
	ax.set_xticks(np.arange(0, max_head) + 0.5, minor=True)
	ax.set_yticks(np.arange(0, max_layer) + 0.5, minor=True)
	ax.grid(which='minor', color='lightgray', linestyle='-', linewidth=0.5, alpha=0.5)
	
	def draw_red_border(ax, pad=8):
		"""
		Draw a red frame around the entire axis (including ticks and labels).
		pad: padding in points
		"""
		fig = ax.get_figure()
		
		# Must render first to obtain an accurate bbox
		fig.canvas.draw()
		
		# Get the bbox of ax in display coordinates (pixels/points)
		bbox = ax.get_tightbbox(fig.canvas.get_renderer())
		
		# Convert to figure-fraction coordinates
		fig_width, fig_height = fig.get_size_inches() * fig.dpi
		
		# Padding in display units
		x0 = (bbox.x0 - pad) / fig_width
		y0 = (bbox.y0 - pad) / fig_height
		x1 = (bbox.x1 + pad) / fig_width
		y1 = (bbox.y1 + pad) / fig_height
		
		rect = FancyBboxPatch(
			(x0, y0),
			x1 - x0,
			y1 - y0,
			transform=fig.transFigure,   # use the figure transform
			fill=False,
			edgecolor='red',
			linewidth=1,
			clip_on=False,
			boxstyle="square,pad=0"
		)
		
		fig.add_artist(rect)

	if is_sub_pic:
		draw_red_border(ax, pad=10) 
			
	return ax 

def draw_line(df, viz_topk=30, title='', roles=None):

	# Create layer-head labels
	df["layer_head"] = df["layer"].astype(str) + "-" + df["head"].astype(str)
	# c_roles = df["role"].unique().tolist() if roles == None else roles
	c_roles = list(df['role'].unique())
	c_roles.sort()
  
	fig, axes = plt.subplots(ncols=len(c_roles), nrows=1, figsize=(25, 3))
	for ax1, role in zip(axes, c_roles):
		df_role = df[df['role']==role]
		df_sorted = df_role.sort_values("logit_scores", ascending=False).reset_index(drop=True).head(viz_topk)
		ax1.plot(
			df_sorted["layer_head"],
			df_sorted["logit_scores"],
			marker="o",
			color="red",
			label="logit_scores"
		)
		ax1.tick_params(axis='y', labelcolor='red')
		if ax1 == axes[0]:
			ax1.set_ylabel(f"logit_diff_recover_degree")
		ax1.set_title(mapping_to_official_role_name(role))


		ax2 = ax1.twinx()
		ax2.plot(
			df_sorted["layer_head"],
			df_sorted["delta_t_patched"],
			marker="x",
			color="blue",
			label="delta_t_patched"
		)
		ax2.tick_params(axis='y', labelcolor='blue')   
		if ax1 == axes[-1]:
			ax2.set_ylabel(f"delta_t_patched")

		ax1.set_xticks(range(len(df_sorted)))
		ax1.set_xticklabels(df_sorted["layer_head"], rotation=90)

		# Show all border lines clearly
		for ax in [ax1, ax2]:
			ax.spines["left"].set_visible(True)
			ax.spines["right"].set_visible(True)
			ax.spines["top"].set_visible(True)
			ax.spines["bottom"].set_visible(True)

	fig.tight_layout()
	plt.show()
	
def viz_score_in_line_graph(all_data, score_column="avg_score", file_output='test.pdf', add_value_number=True):
	df = pd.DataFrame(all_data)
	if len(all_data) > 0:
		model_name = all_data[0]['model_name']
		model_id = model_name.split("/")[-1]

	# paper style
	plt.rcParams.update({
		"font.family":      "serif",
		"font.size":        13,
		"axes.linewidth":   0.8,
		"axes.spines.top":  False,
		"axes.spines.right":False,
		"xtick.direction":  "in",
		"ytick.direction":  "in",
		"xtick.major.size": 4,
		"ytick.major.size": 4,
		"legend.frameon":   False,
		"legend.fontsize":  16,
		"figure.dpi":       300,
	})

	palette = sns.color_palette("tab10", n_colors=df["role"].nunique())[:1]
	all_roles = list(df['role'].unique())
	all_roles.sort()
	fig, axes = plt.subplots(nrows=1, ncols=max(4, len(all_roles)), figsize=(19, 2.7)) 

	
	for i_r, role in enumerate(all_roles):
		topk_max = None
		ax1 = axes[i_r]

		# ----------------------
		def draw_line_subplot(ax_, merged_df_, score_column_, label_text, marker_val="*", color='red' ):

			if len(merged_df_) > 0:
				topk_max = max(merged_df_["top_k"].unique()) 

				merged_df_ = merged_df_.sort_values("top_k", ascending=True).reset_index(drop=True)

				# draw many score columns 
				other_score_columns_ = []
				if isinstance(score_column_, list) and len(score_column_) > 0:
					other_score_columns_ = score_column_[1:]
					score_column_ = score_column_[0]
					for col in other_score_columns_:
						ax_.plot(
							merged_df_["top_k"],
							[e.item() if isinstance(e, torch.Tensor) else e  for e in merged_df_[col]],
							marker=".",
							color=color,
							label=label_text[:5]+col #"sufficient_paper_submit"
						) 

				ax_.plot(
					merged_df_["top_k"],
					[e.item() if isinstance(e, torch.Tensor) else e  for e in merged_df_[score_column_]],
					marker=marker_val,
					color=color,
					label=label_text #"sufficient_paper_submit"
				) 
				# Add value labels
				if add_value_number:
					for x, y in zip(merged_df_["top_k"], merged_df_[score_column_]):
						ax_.annotate(
							f"{y:.3f}",          # format as needed
							(x, y),
							textcoords="offset points",
							xytext=(0, 8),       # 8 points above the marker
							ha="center",
							rotation=90,       
							fontsize=10,
							color=color
						) 
		# ----------------------


		merged_df = df.loc[(df['role']==role)&(df['score_type']=='sufficient')]  
		draw_line_subplot(ax1, merged_df, score_column, label_text='Symb.Suff.', 
					marker_val='x', color='red')
		merged_df = df.loc[(df['role']==role)&(df['score_type']=='sufficient_symbv2')]  
		draw_line_subplot(ax1, merged_df, score_column, label_text='SymbV2.Suff.', 
					marker_val='>', color='pink')
		
		merged_df = df.loc[(df['role']==role)&(df['score_type']=='sufficient_symbv3')]  
		draw_line_subplot(ax1, merged_df, score_column, label_text='SymbV3.Suff.', 
					marker_val='1', color='green')



		merged_df = df.loc[(df['role']==role)&(df['score_type']=='sufficient_paper_submit')] 
		draw_line_subplot(ax1, merged_df, score_column, label_text='sufficient_pp', 
					marker_val='*', color='red')
 
 
		merged_df = df.loc[(df['role']==role)&(df['score_type']=='sufficient_generalized')] 
		draw_line_subplot(ax1, merged_df, score_column, label_text='suff_generalized', 
					marker_val='+', color='red')

		merged_df = df.loc[(df['role']==role)&(df['score_type']=='sufficient_pp_cot')] 
		draw_line_subplot(ax1, merged_df, score_column, label_text='CoTv1.Suff.', 
					marker_val='*', color='purple') 
					
		merged_df = df.loc[(df['role']==role)&(df['score_type']=='sufficient_pp_cot_v2')] 
		draw_line_subplot(ax1, merged_df, score_column, label_text='sufficient_pp_cot_v2', 
					marker_val='*', color='peru') 
					
		merged_df = df.loc[(df['role']==role)&(df['score_type']=='sufficient_pp_cot_v3')] 
		draw_line_subplot(ax1, merged_df, score_column, label_text='CoTv2.Suff.', 
					marker_val='+', color='brown') 
					
		merged_df = df.loc[(df['role']==role)&(df['score_type']=='sufficient_refined')] 
		draw_line_subplot(ax1, merged_df, score_column, label_text='sufficient_refined', 
					marker_val='*', color='green') 
		
		# old circuit by prob change 
		merged_df = df.loc[(df['role']==role)&(df['score_type']=='sufficient_select_by_prob')] 
		draw_line_subplot(ax1, merged_df, 'prob_score', label_text='sufficient_select_by_prob', 
					marker_val='*', color='gray')
 
		merged_df = df.loc[(df['role']==role)& ((df['score_type']=='sufficient_200') | ( df['score_type']=='sufficient_pp_new_format')) ] 
		draw_line_subplot(ax1, merged_df, score_column, label_text='sufficient_new_form', 
					marker_val='*', color='purple')

		# if len(circuit_by_prob_df ) > 0:
		# 	ax1.tick_params(axis='y', labelcolor='pink')
		# 	if ax1 == axes[0]:
		# 		ax1.set_ylabel(f"sufficient_score") 
 
		# ax1.plot(
		# 	merged_df["top_k"],
		# 	merged_df['prob_score'],
		# 	marker="o",
		# 	color="orange",
		# 	label="prob_score"
		# ) 

		ax1.tick_params(axis='y', labelcolor='black')
		if ax1 == axes[0]:
			ax1.set_ylabel(f"Score") 

		ax2 = ax1
		# ax2 = ax1.twinx()
		# if ax1 == axes[-1]:
		# 	ax2.set_ylabel(f"necessity_score") 

		merged_df = df.loc[(df['role']==role)&(df['score_type']=='necessity')]
		draw_line_subplot(ax2, merged_df, score_column, label_text='Symb.Necess.', 
					marker_val='x', color='blue')
		
		merged_df = df.loc[(df['role']==role)&(df['score_type']=='necessity_symbv2')]
		draw_line_subplot(ax2, merged_df, score_column, label_text='SymbV2.Necess.', 
					marker_val='>', color='purple')
		
		merged_df = df.loc[(df['role']==role)&(df['score_type']=='necessity_symbv3')]
		draw_line_subplot(ax2, merged_df, score_column, label_text='SymbV3.Necess.', 
					marker_val='1', color='green')
		
		
		merged_df = df.loc[(df['role']==role)&(df['score_type']=='necessity_paper_submit')]
		draw_line_subplot(ax2, merged_df, score_column, label_text='necessity_pp', 
					marker_val='s', color='blue')
 

		merged_df = df.loc[(df['role']==role)&((df['score_type']=='necessity_200') | (df['score_type']=='necessity_pp_new_format') )]
		draw_line_subplot(ax2, merged_df, score_column, label_text='necessity_new_form', 
					marker_val='s', color='green')


		merged_df = df.loc[(df['role']==role)&(df['score_type']=='necessity_generalized')] 
		draw_line_subplot(ax2, merged_df, score_column, label_text='neces_generalized', 
					marker_val='+', color='green') 
					 
		merged_df = df.loc[(df['role']==role)&(df['score_type']=='necessity_pp_cot')] 
		draw_line_subplot(ax2, merged_df, score_column, label_text='CoTv1.Necess.', 
					marker_val='*', color='green') 

		merged_df = df.loc[(df['role']==role)&(df['score_type']=='necessity_pp_cot_v2')] 
		draw_line_subplot(ax2, merged_df, score_column, label_text='necessity_pp_cot_v2', 
					marker_val='*', color='lime') 

		merged_df = df.loc[(df['role']==role)&(df['score_type']=='necessity_pp_cot_v3')] 
		draw_line_subplot(ax2, merged_df, score_column, label_text='CoTv2.Necess.', 
					marker_val='+', color='olive') 
		

		# merged_df = df.loc[(df['role']==role)&(df['score_type']=='necessity')] 
		# draw_line_subplot(ax2, circuit_by_prob_df, score_column, label_text='necessity_200', 
		# 			marker_val='x', color='blue') 
		
		# ax2.plot(
		# 	merged_df["top_k"],
		# 	merged_df['prob_score'],
		# 	marker="x",
		# 	color="green",
		# 	label="prob_score"
		# ) 

		official_role_name = mapping_to_official_role_name(role)
		if "Triggered" in official_role_name:
			causal_name = "Triggered" + official_role_name.split("Triggered")[-1]
			task_name = official_role_name.split("Triggered")[0].strip()
			official_role_name = f"{task_name} ({causal_name})"
		official_role_name = official_role_name+"\n"+model_id

		ax1.set_title(official_role_name, fontweight='bold',  pad=3)
		ax1.set_xlabel("Top-$k$", fontsize=14)
		# ax1.set_ylabel(" ", fontsize=12)
		# ax.set_ylim(bottom=0)

		if topk_max is not None:
			ax1.set_xticks(np.arange(0, topk_max, 5))
			ax1.set_xticks(np.arange(0, topk_max, 5))
			ax1.set_xticklabels(np.arange(0, topk_max, 5), ha='center')

		# Combine legends
		handles1, labels1 = ax1.get_legend_handles_labels()
		handles2, labels2 = ax2.get_legend_handles_labels()
		if ax1 == axes[0]:
 
			# Add a single shared legend centered below the subplots
			all_handles = handles1 + [e for e in handles2 if e not in handles1]
			all_labels = labels1 + [e for e in labels2 if e not in labels2] 
			
			fig.legend(all_handles,  all_labels, 
			  loc='lower center', ncol=len(all_labels), bbox_to_anchor=(0.5, -0.1), edgecolor='black',)
			# ax1.legend(
			# 	handles1 + [e for e in handles2 if e not in handles1],
			# 	labels1 + [e for e in labels2 if e not in labels2] ,
			# 	frameon=True,
			# 	edgecolor='black',
			# 	# loc='center right',
			# 	loc='upper center', bbox_to_anchor=(0.5, -0.15),
			# 	ncol=4,
			# 	# loc="best"
			# ).set_visible(True)   
		else:
			ax1.legend(  ).set_visible(False)   

		# Show all border lines clearly
		for ax in [ax1, ax2]:
			ax.spines["left"].set_visible(True)
			ax.spines["right"].set_visible(True)
			ax.spines["top"].set_visible(True)
			ax.spines["bottom"].set_visible(True)

		# ax.set_xticks(df["top_k"].unique())

		# ax.set_yticks(np.arange(0, max_layer,run_stick) + 0.5)
		# ax.set_yticklabels(np.arange(0, max_layer,run_stick))
	# plt.title(model_name)

	plt.tight_layout()
	plt.savefig(file_output, bbox_inches='tight')
	plt.show()

def draw_patching_logit_line(model_name, 
							 roles=[ "traversal_alg", 'premise_selection', 'premise_selection_termination',  'rule_selection_id1num'] ):
	model_id = model_name.split("/")[-1]
	model_name_id = model_id 

	# head_role_by_ap, heads_role_by_prev_tok, heads_role_by_causal_span = get_head_roles(model_name=model_name, topk=5, roles=roles)
	# print(len(head_role_by_ap), head_role_by_ap)
	top_k_head= 5

	show_other_intervention = False
	color_heads = []
	# for corrupt_id in [ 'rule_selection', 'premise_selection_termination_reverse', 'premise_selection_termination','premise_selection', "traversal_alg", "traversal_alg"][:]: #   'fact_derivation', 'rule_selection',  , premise_selection 'premise_selection_termination_reverse', 'premise_selection_termination' , 'fact_derivation', 
	df_causal_all = []
	df_decision_all = []
	for corrupt_id in roles: #   'fact_derivation', 'rule_selection',  , premise_selection 'premise_selection_termination_reverse', 'premise_selection_termination' , 'fact_derivation', 
		data_patched_folder = "./data/D_pair_symbv1/ativation_patching"
		indirect_path2 = f'{data_patched_folder}/patch_{model_id}_{corrupt_id}/indirect_effect_logits.pt'
		if os.path.exists(indirect_path2):
			_, _, top_heads2, df_causal = get_indirect_mt_logits(indirect_path2, topk=top_k_head, return_df=True)
			df_causal_all.append(df_causal)
			# break 
		else:
			top_heads2 = []

		indirect_path = f'{data_patched_folder}/patch_{model_id}_{corrupt_id}_patch_prev_tok/indirect_effect_logits.pt' \
			if os.path.exists(f'{data_patched_folder}/patch_{model_id}_{corrupt_id}_patch_prev_tok/indirect_effect_logits.pt') \
				else f'{data_patched_folder}/patch_{model_id}_previous_tok_{corrupt_id}/indirect_effect_logits.pt'
		if os.path.exists(indirect_path):
			_, _, top_heads, df_decision = get_indirect_mt_logits(indirect_path, topk=top_k_head, return_df=True)
			df_decision_all.append(df_decision)
		else:
			top_heads = []

	df_causal_all = pd.concat(df_causal_all, axis=0, ignore_index=True)
	draw_line(df_causal_all, viz_topk=50, title=model_name, roles=roles)

	df_decision_all = pd.concat(df_decision_all, axis=0, ignore_index=True)
	draw_line(df_decision_all, viz_topk=50, title=model_name, roles=roles)

def draw_sufficient_graph(all_files, draw_fig=True, score_column='logit_score',  add_value_number=True, 
						  all_data=None,
						  output_folder='./data/ap/'):

	all_files.sort()

	if all_data is None:
		all_data = []
		stats_count_meaning_sample = {}
		model_name = None
		for file_check in all_files:
			folder_check = "/".join(file_check.split("/")[:-1])
			config = json.load(open(f'{folder_check}/run_config.json'))
			model_name = config['model_name']
			role = config['out_id']

			try:
				results = torch.load(file_check, map_location='cpu')
			except:
				print(f"[---] File error: {file_check}")
				continue
				
			target_tok_probs_in_clean = [v['target_tok_prob_in_clean'] for k, v in results[2].items() if not v['is_weak_corrupted_sample']]
			target_tok_probs_in_corrupt = [v['target_tok_prob_in_corrupt'] for k, v in results[2].items() if not v['is_weak_corrupted_sample']]
			target_tok_probs_in_patched = [v['target_tok_prob_in_patched'] for k, v in results[2].items() if not v['is_weak_corrupted_sample']]

			corrupt_tok_probs_in_clean = [v['target_corrupt_tok_prob_in_clean'] for k, v in results[2].items() if not v['is_weak_corrupted_sample']]
			corrupt_tok_probs_in_corrupt = [v['target_corrupt_tok_prob_in_corrupt'] for k, v in results[2].items() if not v['is_weak_corrupted_sample']]
			corrupt_tok_probs_in_patched = [v['target_corrupt_tok_prob_in_patched'] for k, v in results[2].items() if not v['is_weak_corrupted_sample']]

			prob_ranking_scores = compute_ranking_scores_by_diff_rate(target_tok_probs_in_patched, target_tok_probs_in_clean, target_tok_probs_in_corrupt, 
													corrupt_tok_probs_in_clean, corrupt_tok_probs_in_corrupt, corrupt_tok_probs_in_patched,
													noise_threshold=0.02)
			
			target_tok_logit_in_clean = [v['target_tok_logit_in_clean'] for k, v in results[2].items() ]
			target_tok_logit_in_corrupt = [v['target_tok_logit_in_corrupt'] for k, v in results[2].items() ]
			target_tok_logit_in_patched = [v['target_tok_logit_in_patched'] for k, v in results[2].items() ]

			corrupt_tok_logit_in_clean = [v['target_corrupt_tok_logit_in_clean'] for k, v in results[2].items() ]
			corrupt_tok_logit_in_corrupt = [v['target_corrupt_tok_logit_in_corrupt'] for k, v in results[2].items() ]
			corrupt_tok_logit_in_patched = [v['target_corrupt_tok_logit_in_patched'] for k, v in results[2].items() ]
			logit_scores = compute_ranking_scores_by_diff_rate(target_tok_logit_in_patched, target_tok_logit_in_clean, target_tok_logit_in_corrupt, 
													corrupt_tok_logit_in_clean, corrupt_tok_logit_in_corrupt, corrupt_tok_logit_in_patched,
													noise_threshold=0.5)
			stats_count_meaning_sample[folder_check] =   f'Logit-based count_valid/strong_corr_sample ={len(logit_scores)}/{len(target_tok_logit_in_clean)}'


			flags = [v['is_weak_corrupted_sample'] for k, v in results[2].items() if 'run_patch_' not in k]
			gold_score = sum(target_tok_probs_in_clean) / len(target_tok_probs_in_clean)
			base_score = sum(target_tok_probs_in_corrupt) / len(target_tok_probs_in_corrupt)
			patched_score = sum(target_tok_probs_in_patched) / len(target_tok_probs_in_patched)
		
			
			top_k = len(results[1])
			top_heads = results[1]
			scores = [e for flag, e in zip(flags, results[0]) if flag==False]
			# prob_scores = [(patch_v-corrupt_v) / (clean_v-corrupt_v) for patch_v, clean_v, corrupt_v in zip(target_tok_probs_in_patched, target_tok_probs_in_clean, target_tok_probs_in_corrupt) \
			# 	 if abs(clean_v-corrupt_v) >=0.02 ]
			
			# logit_scores = [logit_score.item() if isinstance(logit_score, torch.Tensor) else logit_score for logit_score, flag, patch_v, clean_v, corrupt_v in zip(results[0], flags, target_tok_probs_in_patched, target_tok_probs_in_clean, target_tok_probs_in_corrupt) \
			# 	if abs(clean_v-corrupt_v) >=0.02 and flag==False ]
			

			# scores = [e for flag, e in zip(flags, results[0]) if flag==False]
			# scores = [e for flag, e in zip(flags, results[0]) if flag==False]
			# print(len(scores))
			avg_score = sum(logit_scores) / len(logit_scores)
			all_data.append({"role": role, "model_name": model_name,
							"top_k": top_k, 'top_heads': top_heads, 'score_type': \
							'sufficient_select_by_prob' if '/eval_sufficient_by_prob/' in file_check else \
							'sufficient_200' if ('/eval_circuit_200/' in file_check and 'sufficient_scores_top' in file_check) else \
							'necessity_200' if ('/eval_circuit_200/' in file_check and 'necessity_scores_top' in file_check) else \
							\
							'sufficient_pp_new_format' if ('/paper_submit_eval_new_data_format_rc/' in file_check and 'sufficient_scores_top' in file_check) else \
							'necessity_pp_new_format' if ('/paper_submit_eval_new_data_format_rc/' in file_check and 'necessity_scores_top' in file_check) else \
							\
							'sufficient_paper_submit' if ('/paper_submit_eval_circuit_all_roles_rc/' in file_check and 'sufficient_scores_top' in file_check) else \
							'necessity_paper_submit' if ('/paper_submit_eval_circuit_all_roles_rc/' in file_check and 'necessity_scores_top' in file_check) else \
							\
							'sufficient_pp_cot' if (('/paper_submit_eval_single_role_cotTempl/' in file_check or "/cotv1/" in file_check )  and 'sufficient_scores_top' in file_check) else \
							'necessity_pp_cot' if (('/paper_submit_eval_single_role_cotTempl/' in file_check or "/cotv1/" in file_check)   and 'necessity_scores_top' in file_check) else \
							\
							'sufficient_pp_cot' if (('/genrealized_eval_single_role_cot/' in file_check  or "/cot_templ/" in file_check) and 'sufficient_scores_top' in file_check) else \
							'necessity_pp_cot' if (('/genrealized_eval_single_role_cot/' in file_check  or "/cot_templ/" in file_check) and 'necessity_scores_top' in file_check) else \
							\
							'sufficient_pp_cot_v2' if (('/paper_submit_eval_single_role_cotTemplV2/' in file_check  ) and 'sufficient_scores_top' in file_check) else \
							'necessity_pp_cot_v2' if (('/paper_submit_eval_single_role_cotTemplV2/' in file_check  ) and 'necessity_scores_top' in file_check) else \
							\
							'sufficient_pp_cot_v3' if (('/paper_submit_eval_single_role_cotTemplV3/' in file_check  or "/cot_templ_v3/" in file_check  or "/cotv2/" in file_check)  and 'sufficient_scores_top' in file_check) else \
							'necessity_pp_cot_v3' if (('/paper_submit_eval_single_role_cotTemplV3/' in file_check or "/cot_templ_v3/" in file_check  or "/cotv2/" in file_check )  and 'necessity_scores_top' in file_check) else \
							\
							'sufficient_symbv3' if (('/symbv3/' in file_check  or "/symbv3/" in file_check)  and 'sufficient_scores_top' in file_check) else \
							'necessity_symbv3' if (('/symbv3/' in file_check or "/symbv3/" in file_check )  and 'necessity_scores_top' in file_check) else \
							\
							'sufficient_symbv2' if (('/symbv2/' in file_check  or "/symbv2/" in file_check)  and 'sufficient_scores_top' in file_check) else \
							'necessity_symbv2' if (('/symbv2/' in file_check or "/symbv2/" in file_check )  and 'necessity_scores_top' in file_check) else \
							\
							'sufficient_generalized' if (('/genrealized_eval_single_role_symbolic/' in file_check or "paper_submit_eval_single_role_fix_traversal/" in file_check ) and 'sufficient_scores_top' in file_check) else \
							'necessity_generalized' if (('/genrealized_eval_single_role_symbolic/' in file_check or "paper_submit_eval_single_role_fix_traversal/" in file_check ) and 'necessity_scores_top' in file_check) else \
							\
							'sufficient_refined' if ('/eval_refined_circuit/' in file_check and 'sufficient_scores_top' in file_check) else \
							'sufficient' if 'sufficient_scores_top' in file_check else \
							'necessity' if 'necessity_scores_top' in file_check else \
							None,
						"logit_score": sum(logit_scores) / len(logit_scores), 
					"prob_score": sum(prob_ranking_scores) / len(prob_ranking_scores),
					'target_tok_probs_in_clean': gold_score, 
					'target_tok_prob_in_corrupt': base_score, 
					'target_tok_prob_in_patched': patched_score})
			
		for k, v in stats_count_meaning_sample.items():
			print(k, v)
	if draw_fig and len(all_files) > 0:
		role_set = list(set([e['role'] for e in all_data]))
		role_set.sort()
		role = "_".join(role_set)
		model_name = all_data[0]['model_name']
		viz_score_in_line_graph(all_data, score_column=score_column, 
						  file_output=f'{output_folder}/circuit_eval_{model_name.split("/")[-1]}_{role}.pdf',
						  add_value_number=add_value_number)
		# viz_score_in_line_graph(all_data, score_column='prob_score')

	return all_data


 
def draw_dist_cie_over_layer_subplot(summary_df, file_out, model_id):

	roles = summary_df["role"].unique()
	
	rule_selection_layer = summary_df[summary_df["role"] == mapping_to_official_role_name('previous_tok_rs_caused_by_ps')].sort_values('score')['layer'].iloc[-1] 

	fig, axes = plt.subplots(
		nrows=1,
		ncols=len(roles),
		figsize=( 3 * len(roles), 2),
		sharex=True
	)

	# case where there is only 1 role
	if len(roles) == 1:
		axes = [axes]

	for ax, role in zip(axes, roles):

		role_df = summary_df[summary_df["role"] == role]

		sns.lineplot(
			data=role_df,
			x="layer",
			y="score",
			marker="o",
			ax=ax
		)
		ax.axvline(x=rule_selection_layer, linestyle='--', color='red')

		ax.set_title(role.replace("_reverse", "")+f"\n{model_id}")
		ax.set_ylabel("")
		ax.grid(True, alpha=0.3)

	axes[-1].set_xlabel("Layer")

	plt.tight_layout()
	plt.savefig(file_out)
	plt.show()

def draw_dist_cie_over_layer(all_data,  top_percentage = 0.15):
	summary = []
	for role_name, tensor in all_data.items():
		# tensor: [N, L, H]
		num_layer = tensor.shape[1]
		num_head = tensor.shape[2]
	
		# # get top-k heads by head dimension
		# topk_values, _ = torch.topk(
		# 	tensor,
		# 	k=TOP_K,
		# 	dim=2
		# )  # shape: [N, L, TOP_K]

		# # mean top-k heads
		# topk_mean = topk_values.mean(dim=2)  # [N, L]

		# # mean qua samples
		# layer_score = topk_mean.mean(dim=0)  # [L]
		head_scores = tensor.mean(dim=0) 
		top_heads = int(top_percentage*num_head)
		top_head_scores, _ = torch.topk(
			head_scores,
			k=top_heads,
			dim=1
		)    
		layer_score = top_head_scores.mean(dim=1) 

		for layer, score in enumerate(layer_score):
			summary.append({
				"role": mapping_to_official_role_name(role_name),
				"layer": layer,
				"score": score.item() if isinstance(score, torch.Tensor) else score 
			})

	summary_df = pd.DataFrame(summary)
	# plt.figure(figsize=(6, 3))

	# sns.lineplot(
	# 	data=summary_df,
	# 	x="layer",
	# 	y="score",
	# 	hue="role",
	# 	marker="o"
	# )

	# plt.title("Top-10 head activation per layer")
	# plt.xlabel("Layer")
	# plt.ylabel("Mean Top-10 Head Value")

	# plt.tight_layout()
	# plt.show()
	return summary_df

 
