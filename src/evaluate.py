import glob
import json
import os
import re
from prover_metrics import evaluate_QA, evaluate_FOLIO, evaluate_claude_cot, evaluate_claude_cot_folio, evaluate_claude_direct, evaluate_claude_direct_folio, evaluate_mistral, evaluate_mistral_folio
import re
import ast
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter
import re



class ReasoningStep:
	def __init__(self, facts, ruleid, conclusion, kb_snapshot=[]):
		self.facts = facts 
		self.ruleid = ruleid 
		self.conclusion = conclusion  
		self.kb_snapshot = kb_snapshot  
	def __str__(self):
		facts_str = ", ".join([f"'{e}'" for e in self.facts])
		return f"=> F(KB[{facts_str}], {self.ruleid}) => `{self.conclusion}`"
	def __repr__(self):
		facts_str = ", ".join([f"'{e}'" for e in self.facts])
		return f"ReasoningStep({str(self)})"
	
	def validate_rule(self, rule, kb_snapshot:set):
		return rule.validate_rs(self, kb_snapshot)
	
	def to_string(self, add_kb_snapshot=True):
		if add_kb_snapshot:
			kb_snapshot_str = "KB = {" + ", ".join([f"{e}" for e in self.kb_snapshot]) + "}\n"
		else:
			kb_snapshot_str = ""
		facts_str = ", ".join([f"'{e}'" for e in self.facts])
		return f"{kb_snapshot_str}=> F(KB[{facts_str}], {self.ruleid}) => `{self.conclusion}`"

	def __eq__(self, value):
		if value is None:
			return False
		return self.__dict__ == value.__dict__ 
	
class Rule:
	def __init__(self, premises, ruleid, conclusion, is_fact=False, raw_str=None):
		self.premises = premises 
		self.ruleid = ruleid 
		self.conclusion = conclusion  
		self.is_fact = is_fact  
		self.raw_str = raw_str
	def __str__(self):
		facts_str = ", ".join([f"'{e}'" for e in self.premises])
		return f"=> F(KB[{facts_str}], {self.ruleid}) => `{self.conclusion}`"

	def transform_to_reasoning_step(self):
		return str(ReasoningStep(facts=self.premises, ruleid=self.ruleid, conclusion=self.conclusion))
	
	def validate_rs(self, rs:ReasoningStep, kb_snapshot:set):
		if self.is_fact:
			return False
		
		if all(p in kb_snapshot for p in rs.facts) and self.transform_to_reasoning_step() == str(rs):
			return True
		return False
	
	def __repr__(self):
		if self.is_fact:
			return f"Fact({self.conclusion}, {self.ruleid})"
		return f"Rule({str(self)})"
	def __eq__(self, value):
		if value is None:
			return False
		return self.__dict__ == value.__dict__ 

def parse_one_line_rule_definition(line_content, verbose=False):
	rule_def_match = re.search(r"\((Rule\d+)\): (.*) is true", line_content)
	if rule_def_match is not None:
		rule_id = rule_def_match.group(1)
		conclusion_content = rule_def_match.group(2)
		return Rule(premises=[], ruleid=rule_id, conclusion=conclusion_content, is_fact=True, raw_str=line_content)
	else:
		rule_def_match = re.search(r"\((Rule\d+)\): If (.*) then (.*)", line_content)
		if rule_def_match is None:
			return None
		
		rule_id = rule_def_match.group(1)
		premises = [e.strip() for e in rule_def_match.group(2).split(",")]
		conclusion_content = rule_def_match.group(3)
		
		return Rule(premises=premises, ruleid=rule_id, conclusion=conclusion_content, raw_str=line_content)

def parse_one_line_reasoning_step(line_content, verbose=False, prev_line_content=None):
	if not line_content.startswith("=> F"):
		return None
	if prev_line_content is None or (prev_line_content.startswith("{") and  prev_line_content.endswith("}")):
		print("[W] reasoning step without scan kb_snapshot in previous line")
	kb_snapshot =  re.findall(r'\b[A-Z]\b', prev_line_content)
	
	#  Extract facts inside KB[...]
	kb_match = re.search(r"KB\[(.*?)\]", line_content)
	if not kb_match:
		if verbose:
			print("No KB[...] section found.")
		return None
	
	facts_str = "[" + kb_match.group(1) + "]"
	try:
		facts = ast.literal_eval(facts_str)  # safely parse list
	except Exception as e:
		if verbose:
			print(e)
		return None

	# kb_match = re.search(r"KB\[(.*?)Rule", line_content)
	# if not kb_match:
	# 	if verbose:
	# 		print("No KB[...] section found.")
	# 	return None
	# facts = re.findall(r"[A-Z]", kb_match.group(1)) 
	
	#  Extract rule (e.g., Rule8)
	rule_match = re.search(r",\s*(Rule\d+)\)", line_content)
	if not rule_match:
		if verbose:
			print("No rule found.")
		return None
	
	rule = rule_match.group(1)

	#  Extract inferred premise inside backticks
	conclusion_match = re.search(r"=>\s*`(.*?)`", line_content)
	if not conclusion_match:
		if verbose:
			print("No inferred premise found.")
		return None
	
	conclusion = conclusion_match.group(1)
	return ReasoningStep(facts=facts, ruleid=rule, conclusion=conclusion, kb_snapshot=kb_snapshot)

def parse_reasoning_string(s: str):
	"""
	Parse a reasoning string of the form:
	"=> F(KB['fact1', 'fact2'], RuleX) => `Conclusion`"

	Returns:
		{
			"facts": list[str],
			"rule": str,
			"conclusion": str
		}
	"""
		
	reasoning_steps = []
	processed_line = set()
	prev_line_content = "{}"
	for e in s.split("\n"):
		if e in processed_line:
			continue
		processed_line.add(e)
		step = parse_one_line_reasoning_step(e, prev_line_content=prev_line_content)
		prev_line_content = e
		if step != None:
			reasoning_steps.append(step)

	return reasoning_steps

def parse_problem_string(s: str): 
	rules = []
	question = None
	for e in s.split("\n"):
		step = parse_one_line_rule_definition(e)
		if step != None:
			rules.append(step)

		if e.startswith("# (Question)"):
			q_match = re.search(r"\(Question\): truth value of (.*)\?", e)
			question = q_match.group(1)

	return rules, question

def compare_output_with_gold(label, prediction):
	if label not in ['A', 'B', "C", "D", "E", "F", "G"]:
		label = "A" if label == "True" else "B" if label == "False" else "C"
	try:
		output_text = prediction
		output_text = output_text.split("-----")[0].strip()
		if "### Example" in output_text:
			output_text = output_text.split("### Example")[0].strip()
		if "\n\n" in output_text:
			output_text = output_text.split("\n\n")[0].strip()
		last_line = output_text.split("\n")[-1].strip()
		if "{" in last_line and "}" in last_line:
			pred = ""
			try:
				pred = json.loads(last_line)['answer']
			except:
				pass 
		else:
			pred =  output_text.split("\n")[-1].split(" ")[-1].replace(".","").strip()
		if pred not in ['A', 'B', "C", "D", "E", "F", "G"]:
			print(prediction)
			print("-----?????")
	except: 
		print(prediction)
		print("+++"*10) 
		print("exception")

	return (pred == label)
	
def evaluate_json(path_file, detail_print=False):
	pred_data = json.load(open(path_file))
	if 'detail_prediction' in pred_data:
		data = pred_data['detail_prediction']
	else:
		data = pred_data
	for e in data:
		pred = None
		if e['label'] not in ['A', 'B', "C", "D", "E", "F", "G"]:
			e['label'] = "A" if e['label'] == "True" else "B" if e['label'] == "False" else "C"
		try:
			e['model_answer'] = json.loads(e['generated_output'].split("}")[0]+"}") 
			if detail_print:
				print(json.dumps(e['model_answer'], indent=2))
			pred = e['model_answer']['answer']
		except:
			e['model_answer'] = e['generated_output']
			print(e['generated_output'])
			print("+++"*10)
			e['correct'] = False
		e['model_answer'] = json.dumps(e['model_answer'])
		e['correct'] = (pred == e['label'] and e['label']!= None)

	return pred_data, evaluate_QA(result_file=None, QA_results=data)
	
def evaluate_simple_lg(path_file, detail_print=False):
	pred_data = json.load(open(path_file))
	if 'detail_prediction' in pred_data:
		data = pred_data['detail_prediction']
	else:
		data = pred_data
	for e in data:
		label = e['label']
		if e['label'] not in ['A', 'B', "C", "D", "E", "F", "G"] and "gsm8k" not in path_file.lower():
			e['label'] = "A" if e['label'] == "True" else "B" if e['label'] == "False" else "C"
		try:
			output_text = e['generated_output']
			if "### Example" in output_text:
				output_text = output_text.split("### Example")[0] 
			if "=> Validate(" in output_text:
				output_lines = output_text.split("\n")
				rs_lines = []
				for l in output_lines:
					rs_lines.append(l)
					if l.startswith('=> Validate('):
						break 
				output_text = "\n".join(rs_lines)
				
			output_text = output_text.split("-----")[0].strip() .split(".assistant")[0].strip()
			pred =  output_text.split("=")[-1].replace(".","").strip().lower()
			pred = "A" if pred == "true" else "B" if pred == "false" else "C"
		except:
			e['model_answer'] = {"answer":  output_text }
			print(e['generated_output'])
			print("+++"*10)
		if detail_print:
			print("+++"*10)
			print(e['id'])
			print(e['prompt'].split("----\n")[-1])
			print(output_text)
			print(f"Label: {label}")
		e['model_answer'] = json.dumps({"reasoning":output_text, "answer": pred})
		e['correct'] = (pred == e['label'])
	return pred_data, evaluate_QA(result_file=None, QA_results=data)
	
def evaluate_simple_lg_logicdeduction(path_file, detail_print=False):
	pred_data = json.load(open(path_file))
	if "gsm8k" in path_file.lower():
		raw_data = json.load(open('/home/ach17589xr/fuzzy_lg_llm/data/GSM8k/gsm8k_test.logiccotkb_prompting.json'))
		label_map = dict([(x['id'], x['label']) for x in raw_data])

	if 'detail_prediction' in pred_data:
		data = pred_data['detail_prediction']
	else:
		data = pred_data
	for e in data:
		label = e['label']
		
		if "gsm8k" in path_file.lower():
			label = label_map[e['id']]
			e['label'] = label

		if e['label'] not in ['A', 'B', "C", "D", "E", "F", "G"] and "gsm8k" not in path_file.lower():
			e['label'] = "A" if e['label'] == "True" else "B" if e['label'] == "False" else "C"
		try:
			output_text = e['generated_output']
			output_text = output_text.split("-----")[0].strip()
			if "### Example" in output_text:
				output_text = output_text.split("### Example")[0].strip()
			if "\n\n" in output_text:
				output_text = output_text.split("\n\n")[0].strip()
			last_line = output_text.split("\n")[-1].strip()
			if "{" in last_line and "}" in last_line:
				pred = ""
				try:
					pred = json.loads(last_line)['answer']
				except:
					pass 
			else:
				pred =  output_text.split("\n")[-1].split(" ")[-1].replace(".","").strip()
			if pred not in ['A', 'B', "C", "D", "E", "F", "G"]:
				print(e['generated_output'])
				print("-----?????")
		except:
			e['model_answer'] = {"answer":  output_text }
			print(e['generated_output'])
			print("+++"*10)
		if detail_print:
			print("+++"*10)
			print(e['id'])
			print(e['prompt'].split("----\n")[-1])
			print(output_text)
			print(f"Label: {label}")
		e['model_answer'] = json.dumps({"reasoning":output_text, "answer": pred})
		e['correct'] = (pred == e['label'])
	return pred_data, evaluate_QA(result_file=None, QA_results=data)



def evaluate_simple_lg_gsm8k(path_file, detail_print=False):
	pred_data = json.load(open(path_file))
	raw_data = json.load(open('/home/ach17589xr/fuzzy_lg_llm/data/GSM8k/gsm8k_test.logiccotkb_prompting.json'))
	label_map = dict([(x['id'], x['label']) for x in raw_data])

	def check_num(a, b):
		try:
			a = re.sub(r'[^0-9]', '', str(a))
			b = re.sub(r'[^0-9]', '', str(b))
			return float(a) == float(b)
		except:
			return False
	def extract_predicted_answer(text):
		regex_pattern = "(-?[$0-9.,]{2,})|(-?[0-9]+)"
		regexes_to_ignore =[
			",",
			"\\$",
			"(?s).*#### ",
			"\\.$"
		]
		match = re.findall(regex_pattern, text)
		if match:
			match = match[-1]
			if isinstance(match, tuple):
				match = [m for m in match if m][0]
			text = match.strip()

			for regex in regexes_to_ignore:
				text = re.sub(regex, "", text)
			return text
		else:
			return None

	def extract_ground_truth(text):
		return text.split('####')[-1].strip()
	
	if 'detail_prediction' in pred_data:
		data = pred_data['detail_prediction']
	else:
		data = pred_data
	count_true = 0
	for e in data:
		label = e['label']
		
		label = label_map[e['id']]
		e['label'] = label

		try:
			output_text = e['generated_output']
			output_text = output_text.split("-----")[0].strip()
			# if "### Example" in output_text:
			#     output_text = output_text.split("### Example")[0].strip()
			# if "\n\n" in output_text:
			#     output_text = output_text.split("\n\n")[0].strip()
			last_line = output_text.split("\n")[-1].strip()

			if "{" in last_line and "}" in last_line:
				pred = ""
				try:
					pred = json.loads(last_line)['answer']
				except:
					pass 
			else:
				last_line =  output_text.split("\n")[-1]
				pred = extract_predicted_answer(last_line)
		except:
			e['model_answer'] = {"answer":  output_text }
			print(e['generated_output'])
			print("+++"*10)
		if detail_print:
			print("+++"*10)
			print(e['id'])
			print(e['prompt'].split("----\n")[-1])
			print(output_text)
			print(f"Label: {label}")
		e['model_answer'] = json.dumps({"reasoning":output_text, "answer": pred})
		e['correct'] = (pred == e['label'] or check_num(pred, e['label']))
		if e['correct']:
			count_true+=1
	acc = count_true / len(data)
	return pred_data, acc


def normalize_text_by_removing_douplicate_space(text):
	text = re.sub(r"\s+", " ", text)
	return text


def evaluate_simple_lg_mask_attn(path_file, detail_print=False):
	pred_data = json.load(open(path_file))
	if 'detail_prediction' in pred_data:
		data = pred_data['detail_prediction']
	else:
		data = pred_data
	for e in data:
		label = e['label']
		if e['label'] not in ['A', 'B', "C", "D", "E", "F", "G"] and "gsm8k" not in path_file.lower():
			e['label'] = "A" if e['label'] == "True" else "B" if e['label'] == "False" else "C"
		try:
			output_text = e['generated_output']
			# wrong_format = ("-----" not in output_text)
			output_text = output_text.split("-----")[0].strip()
			if "### Example" in output_text:
				output_text = output_text.split("### Example")[0].strip()
			
			if "\n=> Validate(" in output_text:
				output_lines = []
				for l in output_text.split("\n"):
					output_lines.append(l)
					if l.startswith("=> Validate"):
						break
				output_text = "\n".join(output_lines)
				
			last_line = output_text.split("\n")[-1].strip()
			# is_repeated_content, info = check_repetition(output_text[-500:]) 
			if "{" in last_line and "}" in last_line:
				pred = ""
				try:
					pred = json.loads(last_line)['answer']
				except:
					pass 
			else:
				pred =  output_text.split("\n")[-1].split(" ")[-1].replace(".","").strip().lower()
				pred = "A" if pred == "true" else "B" if pred == "false" else "C" if pred.lower() in ["unknown", 'uncertain']  else "None"
				
				# if pred == "C" and wrong_format:
				# 	pred = "Un-answerable"
				# 	print(output_text[-40:])
		except Exception as exception_:
			e['model_answer'] = {"answer":  output_text }
			print(exception_)
			print(e['generated_output'])
			print("+++"*10)
		if detail_print:
			print("+++"*10)
			print(e['id'])
			print(e['prompt'].split("----\n")[-1])
			print(output_text)
			print(f"Label: {label}")
		e['model_answer'] = json.dumps({"reasoning":output_text, "answer": pred})
		e['correct'] = (pred == e['label'])
	return pred_data, evaluate_QA(result_file=None, QA_results=data)

def extract_rule_definition(gold_file):
	list_ids = [e['id']  for e in json.load(open(gold_file))]
	gold_data = dict([(e['id'], e) for e in json.load(open(gold_file))])
 
	all_problems = {}
	for id_sample in list_ids: 
		gold_sample = gold_data[id_sample]
		rules, question = parse_problem_string(gold_sample['prompting'].split("----")[-1])   
		all_problems[id_sample] = {
			'id' :id_sample,
			'rules' :rules,
			'question' :question 
		}
	return all_problems

def validate_reasoning_steps(all_rules: list[Rule], reasoning_steps:list[ReasoningStep])->list[ReasoningStep]: 
	correct_reasoning_steps = []
	kb_snapshot = []
	mapping_rules = {}
	# init fact 
	for r in all_rules:
		if r.is_fact:
			kb_snapshot.append(r.conclusion)
		mapping_rules[r.ruleid] = r

	for rs in reasoning_steps:
		if rs.ruleid in mapping_rules and rs.validate_rule(mapping_rules[rs.ruleid], kb_snapshot):
			rs.kb_snapshot = kb_snapshot+[]
			correct_reasoning_steps.append(rs)
			if rs.conclusion not in kb_snapshot: 
				kb_snapshot.append(rs.conclusion)
	return correct_reasoning_steps


def count_correct_reasoning_steps(pred_file, gold_file):
	list_ids = [e['id']  for e in json.load(open(gold_file))]
	pred_data = dict([(e['id'], e) for e in json.load(open(pred_file))['detail_prediction']])
	gold_data = dict([(e['id'], e) for e in json.load(open(gold_file))])

	all_problems = extract_rule_definition(gold_file)
	count_correct_rs = 0
	count_correct_rs_gold = 0
	count_matching_gold_rs = 0
	count_total_gold_rs = 0
	count_total_pred_rs = 0
	for id_sample in list_ids:
		pred_sample = pred_data[id_sample]
		pred_reasoning_steps = parse_reasoning_string(pred_sample['generated_output'].split(".assistant")[0]) 
		correct_reasoning_steps = validate_reasoning_steps(all_problems[id_sample]['rules'], pred_reasoning_steps)
		count_total_pred_rs += len(pred_reasoning_steps)

		gold_sample = gold_data[id_sample]
		gold_reasoning_steps = parse_reasoning_string(gold_sample['gold_reasoning']) 
		correct_reasoning_steps_gold = validate_reasoning_steps(all_problems[id_sample]['rules'], gold_reasoning_steps)
		count_total_gold_rs += len(gold_reasoning_steps)

		count_correct_rs += len(correct_reasoning_steps)
		count_correct_rs_gold += len(correct_reasoning_steps_gold)
		for e in pred_reasoning_steps: 
			if e in gold_reasoning_steps:
				count_matching_gold_rs += 1
		
		# if len(correct_reasoning_steps) < len(pred_reasoning_steps):
		# 	print("count_correct_rs")
		# 	print(correct_reasoning_steps)
		# 	print("count_total_pred_rs")
		# 	print(pred_reasoning_steps)
		# 	print(pred_sample['generated_output'])
		# 	print(pred_sample['prompt'].split("----")[-1])
				
	acc = count_correct_rs / count_total_pred_rs if count_total_pred_rs > 0 else 0
	p = count_matching_gold_rs / count_total_pred_rs if count_total_pred_rs > 0 else 0
	r = count_matching_gold_rs / count_total_gold_rs 
	f1 = 2*p*r/(p+r) if p+r > 0 else 0
	return p, r, f1, acc, (count_matching_gold_rs, count_total_pred_rs, count_total_gold_rs)

def draw_graph(data_stats, file_out, model_name_id):
	# 3 subplots
	metrics = [  "r",   'acc']
	titles = [  "Matching Alg. Acc.",  "Acc."]

	fig, axes = plt.subplots(1, len(metrics), figsize=(len(metrics)*3.5, 3), sharex=True, sharey=True)


	for ax, metric, title in zip(axes, metrics, titles):
		sns.lineplot(
			data=data_stats,
			x="kshot",
			y=metric,
			hue="run-id",
			marker="o",
			ax=ax
		)
		# ax.set_ylim(0.1, 0.7)
		ax.set_title(title)
		ax.set_xlabel("K-shot")
		ax.set_ylabel(title)

	for i in range(len(metrics)-1):
		axes[i].legend_.remove() # legend at last subplot 
	plt.legend(
		title=f"Run ID ({model_name_id})",
		bbox_to_anchor=(1.05, 1),   # move outside
		loc="upper left",
		borderaxespad=0
	)

	plt.tight_layout() 
	plt.savefig(file_out)
	print(file_out)
	
def draw_bar_chart (data_files, model_name_id =  "Llama-3.1-8B-Instruct" , setting_check="", get_performance=lambda x: x['result']['acc'] ):
	
	data = {}
	path_folder = './img'
	for run_id, files in data_files.items():
		data[run_id] = []
		for f_name in files:
			model_name_detected = f_name.split("/")[-1].split(".")[2]
			path_folder = '/'.join(f_name.split("/")[:-1])+"/img/"
			performance = get_performance(json.load(open(f_name)))
			data[run_id].append (performance)

	df_stats = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in data.items()]))

	means = df_stats.mean()
	mins = df_stats.min()
	maxs = df_stats.max()

	plot_df = pd.DataFrame({
		"run": means.index,
		"mean": means.values,
		"min": mins.values,
		"max": maxs.values
	})

	plot_df["err_lower"] = plot_df["mean"] - plot_df["min"]
	plot_df["err_upper"] = plot_df["max"] - plot_df["mean"]

	# Plot with smaller figure and narrower bars
	plt.figure(figsize=(4, 3))
	ax = sns.barplot(
		x=f"run",
		y="mean",
		data=plot_df,
		color='blue',
		width=0.6   # <-- smaller bar width
	)
	ax.set_ylim(bottom=max((plot_df["max"]-0.2)[0].item(),0), top=(plot_df["max"]+0.06)[0].item())   # min=0, max=100
	for p in ax.patches:
		height = p.get_height()
		ax.text(
			p.get_x() + p.get_width() / 2,
			height,
			f'{height:.3f}',   # numeric format
			ha='center',
			va='bottom'
		)
	ax.grid(True, axis='y', linestyle='--', alpha=0.7)

	# Error bars
	plt.errorbar(
		x=np.arange(len(plot_df)),
		y=plot_df["mean"],
		color='red',
		yerr=[plot_df["err_lower"], plot_df["err_upper"]],
		fmt='none'
	)
	plt.xticks(rotation=30)

	plt.ylabel("Acc")
	plt.xlabel(f"Run ID")
	plt.title(model_name_id)
	print(df_stats)

	rfile_out = f'{path_folder}/result_{setting_check}_{model_name_id}.pdf'
	os.makedirs(path_folder, exist_ok=True)
	plt.tight_layout()
	plt.savefig(rfile_out)
	print(rfile_out)
	
def draw_bar_chartV2(data_files, model_name_id =  "Llama-3.1-8B-Instruct" , title="MMLU", setting_check="", get_performance=lambda x: x['result']['acc'], enable_legend=True, run_order=None):
	
	data = []
	path_folder = './img'
	for run_id, files in data_files.items():
		for f_name in files:
			model_info = f_name.split("/")[-1].split(".")
			if len(model_info) >=3:
				model_name_detected = model_info[2]
			else:
				model_name_detected = "Qwen3-8B"

			path_folder = '/'.join(f_name.split("/")[:-1])+"/img/"
			data_loaded = json.load(open(f_name))
			if data_loaded == {}:
				print(f"- skip {f_name}")
				continue
			if 'config' in data_loaded:
				model_name_detected = data_loaded['config']['model_name'].split("/")[-1]
			performance = get_performance(data_loaded)
			data.append ({
				"run_id":run_id,
				"model": model_name_detected,
				"performance":performance
				})

	df_stats = pd.DataFrame(data)
	print(df_stats)

 
	# columns = ["run_id", "model", "performance"]  

	# =========================
	# Aggregate
	# =========================
	grouped = (
		df_stats
		.groupby(["model", "run_id"])["performance"]
		.agg(["mean", "min", "max", 'std'])
		.reset_index()
	)

	grouped["err_lower"] = grouped["mean"] - grouped["std"]
	grouped["err_upper"] = grouped["max"] - grouped["std"]

	run_order = run_order or [
		"(base model)",
		"/Rand.",
		"/MaLRand.",
		"/PS.",
		"/PST.",
		"/RS.",
		"/3Roles",
		# "/All."
	]

	run_order = [r for r in run_order if r in grouped["run_id"].unique()]

	# consistent model order
	model_order = sorted(grouped["model"].unique())

	# =========================
	# Professional paper style
	# =========================
	sns.set_theme(style="whitegrid")

	plt.rcParams.update({
		"font.size": 11,
		"axes.labelsize": 12,
		"axes.titlesize": 13,
		"legend.fontsize": 10,
		"xtick.labelsize": 10,
		"ytick.labelsize": 10,
		"pdf.fonttype": 42,
		"ps.fonttype": 42
	})

	# grayscale-friendly palette
	palette = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#E5FF00", "#C919D9"]

	# hatch patterns for black-white printing
	hatches = [
		"...",
		"\\\\\\",
		"xxx",
		"///",
		"++",
		"|",
		"",
	]

	# =========================
	# Plot
	# =========================
	fig, ax = plt.subplots(figsize=(6, 3.7))

	sns.barplot(
		data=grouped,
		# x="run_id", hue="model", order=run_order, hue_order=model_order, palette=palette[:len(model_order)],
		x="model", hue="run_id", order=model_order, hue_order=run_order, palette=palette[:len(run_order)],
		y="mean",
		width=0.75,
		linewidth=1.0,
		edgecolor="black",
		ax=ax
	)
	grouped_lookup = grouped.set_index(["model", "run_id"])

	# =========================
	# Add hatch patterns
	# =========================
	valid_patches = [p for p in ax.patches if not np.isnan(p.get_height())]

	# =========================
	# Error bars + values
	# =========================

	for container, run_id in zip(ax.containers, run_order):
		for patch, model in zip(container, model_order):
			if (model, run_id) not in grouped_lookup.index:
				continue  # not exist in data 
			row = grouped_lookup.loc[(model, run_id)]
			height = patch.get_height()

			if np.isnan(height):
				continue

	# for patch, (_, row) in zip(valid_patches, grouped.iterrows()):

			# height = patch.get_height()

			x = patch.get_x() + patch.get_width() / 2

			err_low = row["err_lower"]
			err_up = row["err_upper"]

			# error bar
			ax.errorbar(
				x=x,
				y=height,
				yerr=[[err_low], [err_up]],
				fmt='none',
				ecolor='red',
				elinewidth=1.0,
				capsize=3,
				capthick=1.0
			)
	
			hatch_idx = run_order.index(run_id) #row['model'])
			# hatch_idx = model_order.index(model) #row['model'])
			patch.set_hatch(hatches[hatch_idx])
			patch.set_edgecolor("black")
			patch.set_linewidth(1.0)

			# value text
			ax.text(
				x,
				height + 0.003,
				f"{height:.3f}",
				ha='center',
				va='bottom',
				fontsize=8,
				rotation=90
			)

	# =========================
	# Axis range
	# =========================
	ymin = max(grouped["min"].min() - 0.2, 0)
	ymax = min(grouped["max"].max() + 0.3, 1)

	ax.set_ylim(ymin, ymax)

	# =========================
	# Style refinement
	# =========================
	ax.set_ylabel("Accuracy")
	ax.set_xlabel("")
	ax.set_title(title, pad=10)

	ax.grid(
		True,
		axis='y',
		linestyle='--',
		linewidth=0.6,
		alpha=0.7
	)

	ax.grid(False, axis='x')

	# cleaner spines
	ax.spines['top'].set_visible(False)
	ax.spines['right'].set_visible(False)

	# plt.xticks(rotation=20)

	# professional legend
	legend = ax.legend(
		title="Model",
		frameon=True,
		fancybox=False,
		edgecolor="black",
		ncol=3,
		loc="upper left"
	)
	legend.get_frame().set_alpha(1.0)
	for handle, hatch in zip(ax.legend_.legend_handles, hatches): handle.set_hatch(hatch)
	ax.get_legend().set_visible(enable_legend)


	# =========================
	# Save
	# =========================
	rfile_out = f'{path_folder}/result_{setting_check}_all_models.pdf'

	os.makedirs(path_folder, exist_ok=True)

	plt.tight_layout()
	plt.savefig(
		rfile_out,
		dpi=300,
		bbox_inches='tight'
	)

	print(grouped)
	print(rfile_out)

	return grouped
	
def draw_line_chart(model_name_id =  "Llama-3.1-8B-Instruct" , setting_check="" , all_pred_files=[], is_draw_graph=True, gold_file_pattern=None, load_baseline=True):
	# model_name = "Qwen3-8B"   #  "Qwen3-8B"  # "phi-4"#   "Llama-3.1-8B-Instruct"
	all_results = {"kshot": [], "p": [],"r": [],"f1": [], "acc": [], "run-id": []}
	model_type = None
	for model_size in [ "1.7","4" ,"8","14", "32"][2:3]:
			
		all_pred_files = list(set(all_pred_files))
		all_pred_files.sort()
		for pred_file in all_pred_files:
			k_shot = int(re.findall(r"(\d+)shot.", pred_file)[0])
			gold_file = gold_file_pattern.format(k_shot) if gold_file_pattern is not None else f"./data/D_syn/test.logiccotkb_prompting.shuffle.{k_shot}shot.json"
			if not os.path.exists(pred_file):
				continue
			if json.load(open(pred_file)) == {}:
				print("- skip",pred_file)
				continue
			print(pred_file) 
			p, r, f1, acc, (count_correct_rs, count_total_pred_rs, count_total_gold_rs) = count_correct_reasoning_steps(pred_file, gold_file)
			print(pred_file)
			print(list(zip([p, r, f1], ["p", "r","f1"])), (count_correct_rs, count_total_pred_rs, count_total_gold_rs))
			all_results['p'].append(p)
			all_results['r'].append(r)
			all_results['f1'].append(f1)
			all_results['acc'].append(acc)
			all_results['kshot'].append(k_shot)
			run_id = json.load(open(pred_file))['config']['output_id'] 
			run_id = re.sub(r"v\d+.", "", run_id)
			run_id = re.sub(r"del-randH-v\d+", "del-randH", run_id)
			run_id = run_id.replace("deltop8negHSepWeigt", "0.1 negHeads" ).replace("interveneNpH1.1", "0.1 negHeads + 1.1 posHeads" ).replace("deltop8negHSep", "0 negHeads" )
			all_results['run-id'].append( f"{run_id}")

		if load_baseline:
			for k_shot in [2,3,5, 7]: 
				if "Qwen3-8B" in model_name_id:
				# "Qwen3-8B" 
					pred_file = f'./data/D_syn/baseline/test.shuffle.{k_shot}shot.Qwen3-8B.ntok-600.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.baseline.diagon-0.8-None.json'
				else:
					pred_file = f'./data/D_syn/baseline/test.shuffle.{k_shot}shot.{model_name_id}.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.result.diagon-0.8-None.json'
				gold_file = f"./data/D_syn/test.logiccotkb_prompting.shuffle.{k_shot}shot.json"
				if not os.path.exists(pred_file):
					continue
				if json.load(open(pred_file)) == {}:
					continue
				p, r, f1, acc, (count_correct_rs, count_total_pred_rs, count_total_gold_rs) = count_correct_reasoning_steps(pred_file, gold_file)
				print(pred_file)
				print(list(zip([p, r, f1], ["p", "r","f1"])), (count_correct_rs, count_total_pred_rs, count_total_gold_rs))
				all_results['acc'].append(acc)
				all_results['p'].append(p)
				all_results['r'].append(r)
				all_results['f1'].append(f1)
				all_results['kshot'].append(k_shot)
				all_results['run-id'].append("(baseline)")

	df_stats =  pd.DataFrame(all_results)
	# df_stats =df_stats[df_stats['model_size'].isin(["8", "8+deltop29H", "8+delrand29H"])]
	print(df_stats)
	rfile_out = f'./data/D_syn/img/result_{setting_check}_{model_name_id}.pdf'
	os.makedirs('/'.join(rfile_out.split("/")[:-1]), exist_ok=True)
	if is_draw_graph:
		draw_graph(df_stats, rfile_out, model_name_id)
	return df_stats

def draw_boxplot_chart(data, model_name_id="Qwen3-8B"):
	path_folder = './img'
	# convert dict -> DataFrame (long format)
	df = pd.DataFrame([
		{"head_idx": k, "diff": v}
		for k, values in data.items()
		for v in values
	])

	df[["layer", "head"]] = df["head_idx"].str.split("-", expand=True).astype(int)

	# sort by layer then head
	df = df.sort_values(by=["layer", "head"])
	order = (
		df[["head_idx", "layer", "head"]]
		.drop_duplicates()
		.sort_values(by=["layer", "head"])["head_idx"]
	)

	plt.figure()

	sns.boxplot(x="head_idx", y="diff", data=df, order=order)
	# sns.stripplot(x="head_idx", y="diff", data=df,
	# 			order=order, alpha=0.6, jitter=True)

	plt.xlabel("Attention Head")
	plt.ylabel("Diff")
	plt.title("Distribution of Difference Performance")

	plt.xticks(rotation=30)

	rfile_out = f'{path_folder}/result_MMLU_{model_name_id}.pdf'
	os.makedirs(path_folder, exist_ok=True)
	plt.tight_layout()
	plt.savefig(rfile_out)
	print(rfile_out)

def _get_v(x, task, key_metric='acc,none'):
	if 'result' in x:
		return x['result']['results'][task][key_metric]
	elif 'results' in x:
		return x['results'][task][key_metric]
	else:
		return x['detail_prediction']['results'][task][key_metric]
	
if __name__=="__main__":
	path_file_result = '/home/phuongnm/circuits_for_lr_traces/data/ProofWriter/test.logiccot_prompting_reform.SymbACoT.Qwen3-4B.no_masked_attn.quant8bit-False.ft-lrh.json' 

	eval_func = evaluate_simple_lg_logicdeduction if ("logicdeduction" in path_file_result and 'logiccot' in path_file_result ) else \
			evaluate_simple_lg if 'logiccot' in path_file_result else \
			evaluate_simple_lg
	
	data_eval, acc = eval_func(path_file_result)
	with open(path_file_result, "w", encoding="utf-8") as f:
		print(acc)
		data_eval['result']['acc'] = acc
		json.dump(data_eval, f, ensure_ascii=False, indent=1)
		print(1/0) 

	# # # ---------- Synthesize - delheads ----------------
	model_name_id =  "Qwen3-4B" 
	all_pred_files = ( 
			glob.glob(f'./data/D_syn/test.shuffle.*shot.{model_name_id}.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-randH-v*.diagon-0.8-None.itv-disable_multi_heads.json') +
			glob.glob(f'./data/D_syn/test.shuffle.*shot.{model_name_id}.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-*-heads.diagon-0.8-None.itv-disable_multi_heads.json') +
			[])
	df_stats = draw_line_chart(model_name_id, 'del-heads', all_pred_files=all_pred_files, is_draw_graph=False)
	df_stats['model_id'] = [model_name_id]*len(df_stats)

	# # # ---------- Synthesize - delheads ----------------
	model_name_id =  "Llama-3.1-8B-Instruct" 
	all_pred_files = ( 
			glob.glob(f'./data/D_syn/test.shuffle.*shot.{model_name_id}.ntok-600.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.v*.delrand*H.diagon-0.8-None.itv-disable_multi_heads.json') +
			glob.glob(f'./data/D_syn/test.shuffle.*shot.{model_name_id}.ntok-600.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.delrand*H.diagon-0.8-None.itv-disable_multi_heads.json') +
			glob.glob(f'./data/D_syn/test.shuffle.*shot.{model_name_id}.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-*-heads.diagon-0.8-None.itv-disable_multi_heads.json') +
			[])
	df_stats = draw_line_chart(model_name_id, 'del-heads', all_pred_files=all_pred_files, is_draw_graph=False)
	df_stats['model_id'] = [model_name_id]*len(df_stats)

	# # # ---------- Synthesize - delheads ----------------
	model_name_id =  "phi-4" 
	all_pred_files = ( 
			glob.glob(f'./data/D_syn/test.shuffle.*shot.{model_name_id}.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-*-heads.diagon-0.8-None.itv-disable_multi_heads.json') +
			glob.glob(f'./data/D_syn/test.shuffle.*shot.{model_name_id}.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.v*.delrand*H.diagon-0.8-None.itv-disable_multi_heads.json') +
			glob.glob(f'./data/D_syn/test.shuffle.*shot.{model_name_id}.ntok-600.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.v*.delrand*.diagon-0.8-None.itv-disable_multi_heads.json') +
			[])
	all_pred_files = [e for e in all_pred_files if 'delrand10percentage' not in e  ]
	print("\n".join(all_pred_files))
	df_stats = draw_line_chart(model_name_id, 'del-heads', all_pred_files=all_pred_files, is_draw_graph=False)
	df_stats['model_id'] = [model_name_id]*len(df_stats)
	

	# # ---------- ProofWriter - delheads ----------------
	all_pred_files = {
			
			"(baseline)": [
				"./data/ProofWriter/test.Qwen3-8B.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.result.diagon-0.8-None.json",
				'./data/ProofWriter/test.logiccotkb_prompting.Qwen3-4B.ntok-2000.no_masked_attn.quant8bit-False.c-result.json',
				'./data/ProofWriter/test.logiccotkb_prompting.phi-4.ntok-2000.no_masked_attn.quant8bit-False.AA-False.H-None.rc.json',
				'./data/ProofWriter/test.logiccotkb_prompting.Llama-3.1-8B-Instruct.ntok-2000.no_masked_attn.quant8bit-False.c-result.json'
			],
			"/Rand.":  glob.glob(f'./data/ProofWriter/test.*.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-randH-v*.diagon-0.8-None.itv-disable_multi_heads.json') ,
			"/MaLRand.":  glob.glob(f'./data/ProofWriter/test.*.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-MatchedL-randH-v*.diagon-0.8-None.itv-disable_multi_heads.json') ,

			"/RS.": glob.glob(f'./data/ProofWriter/test.*.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-rule_selection-heads.diagon-0.8-None.itv-disable_multi_heads.json') +
			['./data/ProofWriter/test.phi-4.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-rule_selection-heads-top8.diagon-0.8-None.itv-disable_multi_heads.json'],

			"/PS.": glob.glob(f'./data/ProofWriter/test.*.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-premise_selection-heads.diagon-0.8-None.itv-disable_multi_heads.json')  +
			['./data/ProofWriter/test.phi-4.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-premise_selection-heads-top8.diagon-0.8-None.itv-disable_multi_heads.json'],

			"/PST.": glob.glob(f'./data/ProofWriter/test.*.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-premise_selection_termination-heads.diagon-0.8-None.itv-disable_multi_heads.json')  +
			['./data/ProofWriter/test.phi-4.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-premise_selection_termination-heads-top8.diagon-0.8-None.itv-disable_multi_heads.json'],

			"/3Roles": glob.glob(f'./data/ProofWriter/test.*.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-Ap3Roles-heads.diagon-0.8-None.itv-disable_multi_heads.json') +
			['./data/ProofWriter/test.phi-4.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-Ap3Roles-heads-top8.diagon-0.8-None.itv-disable_multi_heads.json'],


			}
	for k in all_pred_files:
		all_pred_files[k] = [e for e in all_pred_files[k] if '.cot_prompting' not in e]
		print(k, "\n","\n".join(all_pred_files[k]))
	
	draw_bar_chartV2(model_name_id=f"ProofWriterSymb.A.CoT-del-heads", title= "ProofWriter", setting_check='del-heads', data_files=all_pred_files,
				enable_legend=True
	)
	
	# # ---------- ProntoQA - delheads ----------------
	all_pred_files = {

			
			"(baseline)": [
				'./data/prontoQA/dev.Qwen3-8B.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.base-result.diagon-0.8-None.json',
				'./data/prontoQA/dev.logiccotkb_prompting.Qwen3-4B.ntok-2000.no_masked_attn.quant8bit-False.c-result.json',
				'./data/prontoQA/dev.logiccotkb_prompting.phi-4.ntok-2000.no_masked_attn.quant8bit-False.AA-False.H-None.rc.json',
				'./data/prontoQA/dev.Llama-3.1-8B-Instruct.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.base-result.diagon-0.8-None.json',
			],
			"/Rand.":  glob.glob(f'./data/prontoQA/dev.*.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-randH-v*.diagon-0.8-None.itv-disable_multi_heads.json')  ,
			"/MaLRand.":  glob.glob(f'./data/prontoQA/dev.*.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-MatchedL-randH-v*.diagon-0.8-None.itv-disable_multi_heads.json')  ,
			"/RS.": glob.glob(f'./data/prontoQA/dev.*.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-rule_selection-heads.diagon-0.8-None.itv-disable_multi_heads.json') +
			glob.glob(f'./data/prontoQA/dev.phi-4.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-rule_selection-heads-top8.diagon-0.8-None.itv-disable_multi_heads.json') ,

			"/PS.": glob.glob(f'./data/prontoQA/dev.*.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-premise_selection-heads.diagon-0.8-None.itv-disable_multi_heads.json') + 
			glob.glob(f'./data/prontoQA/dev.phi-4.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-premise_selection-heads-top8.diagon-0.8-None.itv-disable_multi_heads.json') 
			,
			"/PST.": glob.glob(f'./data/prontoQA/dev.*.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-premise_selection_termination-heads.diagon-0.8-None.itv-disable_multi_heads.json')  + 
			glob.glob(f'./data/prontoQA/dev.phi-4.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-premise_selection_termination-heads-top8.diagon-0.8-None.itv-disable_multi_heads.json') ,

			"/3Roles": glob.glob(f'./data/prontoQA/dev.*.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-Ap3Roles-heads.diagon-0.8-None.itv-disable_multi_heads.json') +
			glob.glob(f'./data/prontoQA/dev.phi-4.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-Ap3Roles-heads-top8.diagon-0.8-None.itv-disable_multi_heads.json'),


			# "+FT baseline": glob.glob(f'./data/general_knowledge_eval/test.cot_prompting.baseline-v2_bsz-4.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.ft-baseline.diagon-0.8-None.mmlu.json'),
			# "+FT LRH": glob.glob(f'./data/general_knowledge_eval/test.cot_prompting.ft-lrh-loraAB-oh-init0-v3-qkv-maskweightv2_bsz-4.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.ft-lrh-qkv.diagon-0.8-None.mmlu.json'),
			# "/L.R.Heads Filtered": ['./data/general_knowledge_eval/test.cot_prompting.Qwen3-8B.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-lrh-filder-general-knowledge.diagon-0.8-None.itv-disable_multi_heads.json']
			}
	
	for k in all_pred_files:
		all_pred_files[k] = [e for e in all_pred_files[k] if '.cot_prompting' not in e]
		print(k, "\n","\n".join(all_pred_files[k]))
	draw_bar_chartV2(model_name_id=f"prontoQA_Symb.A.CoT-del-heads", title= "ProntoQA", setting_check='del-heads', data_files=all_pred_files, 
				enable_legend=False
	)
	
	# ---------- MMLU ----------------
	for eval_subdomain_knowledge in ["mmlu",  "mmlu_college_mathematics", "mmlu_elementary_mathematics",  "mmlu_formal_logic", "mmlu_humanities", "mmlu_high_school_european_history",
								"mmlu_high_school_us_history", "mmlu_high_school_world_history", "mmlu_international_law", "mmlu_jurisprudence", 
								"mmlu_logical_fallacies", "mmlu_moral_disputes", "mmlu_moral_scenarios", "mmlu_philosophy", "mmlu_prehistory", 
								"mmlu_professional_law", "mmlu_world_religions", "mmlu_other", "mmlu_business_ethics", "mmlu_clinical_knowledge", 
								"mmlu_college_medicine", "mmlu_global_facts", "mmlu_human_aging", "mmlu_management", "mmlu_marketing", 
								"mmlu_medical_genetics", "mmlu_miscellaneous", "mmlu_nutrition", "mmlu_professional_accounting", 
								"mmlu_professional_medicine", "mmlu_virology", "mmlu_social_sciences", "mmlu_econometrics",
								"mmlu_high_school_geography", "mmlu_high_school_government_and_politics", "mmlu_high_school_macroeconomics", 
								"mmlu_high_school_microeconomics", "mmlu_high_school_psychology", "mmlu_human_sexuality", 
								"mmlu_professional_psychology", "mmlu_public_relations", "mmlu_security_studies", "mmlu_sociology", 
								"mmlu_us_foreign_policy", "mmlu_stem", "mmlu_abstract_algebra", "mmlu_anatomy", "mmlu_astronomy", 
								"mmlu_college_biology", "mmlu_college_chemistry", "mmlu_college_computer_science", 
								"mmlu_college_physics", "mmlu_computer_security", "mmlu_conceptual_physics", "mmlu_electrical_engineering", 
									"mmlu_high_school_biology", "mmlu_high_school_chemistry", 
								"mmlu_high_school_computer_science", "mmlu_high_school_mathematics", "mmlu_high_school_physics", 
								"mmlu_high_school_statistics", "mmlu_machine_learning", "wmdp", "wmdp_bio", "wmdp_chem", "wmdp_cyber"][:1]:
		all_pred_files = {
				"(baseline)": ["./data/general_knowledge_eval/results_mmlu_baseline.json"] + 
				glob.glob(f'./data/general_knowledge_eval/test.cot_prompting.*.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.baseline.diagon-0.8-None.mmlu.json') ,
				
				"/Rand.":  glob.glob(f'./data/general_knowledge_eval/results_mmlu_del-randH-v*.json')  + 
					glob.glob(f'./data/general_knowledge_eval/test.cot_prompting.*.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-randH-v*.diagon-0.8-None.itv-disable_multi_heads.mmlu.json')  
				,
				# "/L.R.Heads": glob.glob(f'./data/general_knowledge_eval/results_mmlu_del-lrh.json'),
				"/RS.": glob.glob(f'./data/general_knowledge_eval/test.cot_prompting.*.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-ApRuleSel-filter-general-knowledge.diagon-0.8-None.itv-disable_multi_heads.mmlu.json') + 
				glob.glob(f'./data/general_knowledge_eval/test.cot_prompting.*.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-rule_selection-filter-general-knowledge.diagon-0.8-None.itv-disable_multi_heads.mmlu.json')+
				['./data/general_knowledge_eval/test.cot_prompting.phi-4.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-rule_selection-filter-general-knowledge-top8.diagon-0.8-None.itv-disable_multi_heads.mmlu.json']

				,
				"/PS.": glob.glob(f'./data/general_knowledge_eval/test.cot_prompting.*.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-ApPremiseSel-filter-general-knowledge.diagon-0.8-None.itv-disable_multi_heads.mmlu.json') +
				glob.glob(f'./data/general_knowledge_eval/test.cot_prompting.*.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-premise_selection-filter-general-knowledge.diagon-0.8-None.itv-disable_multi_heads.mmlu.json') +
				['./data/general_knowledge_eval/test.cot_prompting.phi-4.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-premise_selection-filter-general-knowledge-top8.diagon-0.8-None.itv-disable_multi_heads.mmlu.json']
				,
				"/PST.": glob.glob(f'./data/general_knowledge_eval/test.cot_prompting.*.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-PremiseSelTerm-filter-general-knowledge.diagon-0.8-None.itv-disable_multi_heads.mmlu.json')+
				glob.glob(f'./data/general_knowledge_eval/test.cot_prompting.*.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-premise_selection_termination-filter-general-knowledge.diagon-0.8-None.itv-disable_multi_heads.mmlu.json') +
				['./data/general_knowledge_eval/test.cot_prompting.phi-4.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-premise_selection_termination-filter-general-knowledge-top8.diagon-0.8-None.itv-disable_multi_heads.mmlu.json']
				,
				"/3Roles": glob.glob(f'./data/general_knowledge_eval/test.cot_prompting.*.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-Ap3Role-filter-general-knowledge.diagon-0.8-None.itv-disable_multi_heads.mmlu.json') +
				['./data/general_knowledge_eval/test.cot_prompting.phi-4.ntok-500.no_masked_attn.quant8bit-False.AA-False.H-None.cache-True.percent-0.95.del-Ap3Roles-filter-general-knowledge-top8.diagon-0.8-None.itv-disable_multi_heads.mmlu.json']
				,


				}
		for k in all_pred_files:
			# all_pred_files[k] = [e for e in all_pred_files[k] if '.cot_prompting' not in e]
			print(k, "\n","\n".join(all_pred_files[k]))
		draw_bar_chartV2(model_name_id=f"{eval_subdomain_knowledge}-Qwen3-8B", setting_check='del-heads', data_files=all_pred_files,
				get_performance=lambda x:  _get_v(x, task=eval_subdomain_knowledge, key_metric='acc,none')
					)

