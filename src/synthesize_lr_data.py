import glob
import os
import random
import copy
from dataclasses import dataclass, field
import re, json

from typing import List, Dict, Tuple, Optional
from transformers import AutoTokenizer

# Data structures
@dataclass
class Rule:
	id: int
	premises: list[str]   # ["A", "B"]
	conclusion: str       # "C"
	is_fact: bool = False # True if "X is true"

@dataclass
class LogicProblem:
	rules: list[Rule]
	question: str
	answer: bool
	reasoning_chain: list[dict]  # track ground truth chain

@dataclass 
class PatchPair:
	id: int
	clean: str
	corrupt: str
	corrupt_type: str
	# Ground truth for verify activation patching
	clean_answer: str
	corrupt_answer: str
	# Which subtask was corrupt
	corrupted_subtask: str  # "premise_selection" | "rule_selection"
	# Token positions (position to patch)
	key_token_positions: dict

# Forward chaining solver
def forward_chain(rules: list[Rule], question: str) -> tuple[bool, list[dict]]:
	"""
	return (answer, reasoning_chain)
	reasoning_chain  = list steps of ground truth trace
	"""
	# Init KB from facts
	KB = list()
	for rule in rules:
		if rule.is_fact:
			if rule.conclusion not in KB:
				KB.append(rule.conclusion)
	
	chain = []
	changed = True
	
	while changed and (question not in KB):
		changed = False
		for rule in rules:
			if rule.is_fact:
				continue
			if rule.conclusion in KB:
				continue
			if all(p in KB for p in rule.premises):
				if rule.conclusion not in KB:
					KB.append(rule.conclusion)
				chain.append({
					"used_premises": rule.premises,
					"rule_id": rule.id,
					"derived": rule.conclusion,
					"kb_snapshot": copy.copy(KB)
				})
				changed = True
				if question in KB: 
					break
	
	return (question in KB), chain

# Forward chaining solver
def forward_chain_bfs(rules: list[Rule], question: str) -> tuple[bool, list[dict]]:
	"""
	return (answer, reasoning_chain)
	reasoning_chain  = list steps of ground truth trace
	"""
	# Init KB from facts
	KB = list()
	for rule in rules:
		if rule.is_fact:
			if rule.conclusion not in KB:
				KB.append(rule.conclusion)
	
	chain = []
	changed = True
	

	while changed and (question not in KB):
		changed = False

		for token in list(KB):
			if question in KB:
				break

			candidate_rules = [
				r for r in rules
				if not r.is_fact
				and r.id not in rules
				and r.conclusion not in KB
				and token in r.premises
				and all(p in KB for p in r.premises)
			]
			
			for rule in candidate_rules:
				if rule.is_fact:
					continue
				if rule.conclusion in KB:
					continue
				if all(p in KB for p in rule.premises):
					if rule.conclusion not in KB:
						KB.append(rule.conclusion)
					chain.append({
						"used_premises": rule.premises,
						"rule_id": rule.id,
						"derived": rule.conclusion,
						"kb_snapshot": copy.copy(KB)
					})
					changed = True
					if question in KB: 
						break
	
	return (question in KB), chain

# Forward chaining solver
def forward_chain_dfs(rules: list[Rule], question: str) -> tuple[bool, list[dict]]:
	"""
	DFS forward chaining: scan premises depth-first.
	Whenever a new token is derived, immediately dive deeper
	instead of revisiting the full rule set again (BFS-style).
	"""
	# Init KB from facts
	KB = []
	for rule in rules:
		if rule.is_fact and rule.conclusion not in KB:
			KB.append(rule.conclusion)

	chain = []
	used_rules = set()  # avoid reusing a rule that has already fired

	def dfs(current_token: str) -> bool:
		"""
		From current_token, find all rules whose current_token
		appears in the premises and fire them recursively.
		"""
		if question in KB:
			return True

		# Find rules whose current_token is a premise
		# and all other premises are already in the KB
		candidate_rules = [
			r for r in rules
			if not r.is_fact
			and r.id not in used_rules
			and r.conclusion not in KB
			and current_token in r.premises
			and all(p in KB for p in r.premises)
		]

		for rule in candidate_rules:
			if rule.conclusion in KB:
				continue

			# Fire rule
			used_rules.add(rule.id)
			KB.append(rule.conclusion)
			chain.append({
				"used_premises": rule.premises,
				"rule_id": rule.id,
				"derived": rule.conclusion,
				"kb_snapshot": copy.copy(KB)
			})

			if question in KB:
				return True

			# Dive deeper from the newly derived token
			if dfs(rule.conclusion):
				return True

		return False

	# Start DFS from each fact token
	for token in list(KB):
		if question in KB:
			break
		dfs(token)

	return (question in KB), chain

def forward_chain_bfs_dfs_hybrid(rules: list[Rule], question: str) -> tuple[bool, list[dict]]:
    """
    BFS-DFS Hybrid forward chaining:
    - BFS selects each token in the initial KB (top-level frontier)
    - From each selected token, DFS explores up to max_depth=2 steps deep
    - After DFS exhausts a token, BFS moves on to the next sibling
    """
    # Initialize KB from facts
    KB = []
    for rule in rules:
        if rule.is_fact and rule.conclusion not in KB:
            KB.append(rule.conclusion)

    chain = []
    used_rules = set()

    def dfs_depth(current_token: str, current_depth: int, max_depth: int) -> bool:
        """
        DFS from current_token, limited to max_depth steps.
        Exhausts all children of each node in DFS order before backtracking.
        """
        if question in KB:
            return True
        if current_depth >= max_depth:
            # Reached depth ceiling, stop recursing
            return False

        # Find all fireable rules whose premise includes current_token
        # and all other premises are already satisfied in KB
        candidate_rules = [
            r for r in rules
            if not r.is_fact
            and r.id not in used_rules
            and r.conclusion not in KB
            and current_token in r.premises
            and all(p in KB for p in r.premises)
        ]

        for rule in candidate_rules:
            if rule.conclusion in KB:
                continue

            # Fire rule: derive new conclusion and record the step
            used_rules.add(rule.id)
            KB.append(rule.conclusion)
            chain.append({
                "used_premises": rule.premises,
                "rule_id": rule.id,
                "derived": rule.conclusion,
                "phase": "DFS",
                "dfs_depth": current_depth + 1,  # current depth level within this DFS pass
                "kb_snapshot": copy.copy(KB)
            })

            if question in KB:
                return True

            # Recurse deeper from the newly derived node
            if dfs_depth(rule.conclusion, current_depth + 1, max_depth):
                return True

        return False

    # BFS loop: iterate over each token in the initial KB snapshot
    # New nodes derived during DFS are NOT added back to the BFS queue;
    # BFS only iterates over the original top-level frontier
    bfs_queue = list(KB)
    visited_bfs = set()

    for token in bfs_queue:
        if question in KB:
            break
        if token in visited_bfs:
            continue

        visited_bfs.add(token)

        # Record BFS selection event so the trace clearly shows
        # which phase is active at each step
        # chain.append({
        #     "used_premises": [],
        #     "rule_id": None,
        #     "derived": None,
        #     "phase": "BFS_SELECT",   # marks that BFS is selecting this token
        #     "bfs_token": token,
        #     "kb_snapshot": copy.copy(KB)
        # })

        # From this BFS-selected token, run DFS up to depth=2
        dfs_depth(token, current_depth=0, max_depth=2)

    return (question in KB), chain

INSTRUCTION_PROMPT= "### Given list of facts and rules:"

def format_problem(rules: list[Rule], question: str, 
				chain: list[dict], answer: bool,
				include_chain: bool = True,
				use_kb_snapshot=True,
				use_validate_signal=True,
				instruction_prompt=INSTRUCTION_PROMPT,
				) -> str:
	# Format problem => string
	
	lines = [instruction_prompt]
		
	for rule in rules:
		if rule.is_fact:
			lines.append(f"# (Rule{rule.id}): {rule.conclusion} is true")
		else:
			premises_str = ", ".join(rule.premises)
			lines.append(f"# (Rule{rule.id}): If {premises_str} then {rule.conclusion}")
	
	lines.append(f"# (Question): truth value of {question}?")
	
	if not include_chain:
		lines.append(f"# (Answer): {answer}")
		return "\n".join(lines)
	
	# Render reasoning chain
	lines.append(f"# (Answer): Start from the object mentioned in the question: {question}")
	
	# Init KB display
	facts = [r.conclusion for r in rules if r.is_fact]
	kb_display = "{" + ", ".join(facts) + "}"
	if use_kb_snapshot:
		lines.append(f"KB = {kb_display}")
	
	for step in chain:
		premises_str = "KB[" + ", ".join([f"'{p}'" for p in step["used_premises"]]) + "]"
		lines.append(
			f"=> F({premises_str}, Rule{step['rule_id']}) => `{step['derived']}`"
		)
		kb_str = "{" + ", ".join(step["kb_snapshot"]) + "}"
		if use_kb_snapshot:
			lines.append(f"KB = {kb_str}")
	
	result = "True" if answer else "False"
	if use_validate_signal:
		lines.append(f"=> Validate(KB, Question=`{question}`) = {result}.")
	else:
		lines.append(f"=> Answer = {result}.")
	
	return "\n".join(lines)


def corrupt_premise_selection(
	rules: list[Rule], 
	chain: list[dict],
	question: str
) -> Optional[tuple[list[Rule], str]]:
	"""
	Corrupt Type 1: Change fact premises
	-> Wrong source for reasoning
	
	Strategy: Delete fact which reasoning chain depend on
	"""
	# Corrupt strategies
	
	# Find the facts in chain
	used_premises_in_chain = list()
	for step in chain:
		for p in step["used_premises"]:
			if p not in used_premises_in_chain:
				used_premises_in_chain.append(p)
	
	# Fact in KB overlap with reasoning chain
	critical_facts = [
		r for r in rules 
		if r.is_fact and r.conclusion in used_premises_in_chain
	]
	
	if not critical_facts:
		return None
	
	# Choose 1 fact to corrupt by ANOTHER letter
	target_fact = random.choice(critical_facts)
	all_letters = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
	used_letters = {r.conclusion for r in rules}
	unused = list(all_letters - used_letters)
	
	if not unused:
		return None
	
	corrupt_replacement_fact = None
	corrupt_rules = copy.deepcopy(rules)
	for r in corrupt_rules:
		if r.id == target_fact.id:
			corrupt_replacement_fact = random.choice(unused) 
			r.conclusion = corrupt_replacement_fact # Replace with no meaning letter
			break
	
	corrupt_answer, corrupt_chain = forward_chain(corrupt_rules, question)
	def validate_structure(
		clean_chain: list[dict],
		corrupt_chain: list[dict],
		target_fact_conclusion: str,
		corrupt_replacement: str,
		out_info={}):

		# check structure of corrupt prompt to ensure that they share the same structure with clean prompt 
		# check the reasoning chain from start to the first time use premise selection saved in "target_fact.conclusion"
		# if relax_equal(corrupt reasoning chain, clean reasoning chain): # (condition accept for replace token target_fact.conclusion->corrupt_replacement_fact, 
		# other token should be the same)
		#   return True 
		# else: return False
		#
		# e.g., this is acceptatble case:   
		# CORRUPT TYPE: premise_selection |  I => Y
		# 
		# --- CLEAN PROMPT ---
		# ### Given list of facts and rules:
		# # (Rule1): I is true
		# ...
		# KB = {I, L, A}
		# => F(KB['L'], Rule7) => `H`
		# KB = {I, L, A, H}
		# => F(KB['I ...

		# --- CORRUPT PROMPT ---
		# ### Given list of facts and rules:
		# # (Rule1): Y is true
		# ...
		# KB = {Y, L, A}
		# => F(KB['L'], Rule7) => `H`
		# KB = {Y, L, A, H}
		# => F(KB['H ...  
 

		# first step use target_fact as premise
		first_use_idx = None
		for i, step in enumerate(clean_chain):
			if target_fact_conclusion in step["used_premises"]:
				first_use_idx = i
				break
		if first_use_idx is None:
			return False

		if len(corrupt_chain) <= first_use_idx:
			return False

		def relax_equal_token(a: str, b: str) -> bool:
			"""Token a (clean) == token b (corrupt) sau khi relax replacement."""
			if a == b:
				return True
			if a == target_fact_conclusion and b == corrupt_replacement:
				return True
			return False

		def relax_equal_premises(clean_premises: list[str], 
								corrupt_premises: list[str], 
								max_checking_pos=None) -> bool:
			if max_checking_pos is not None:
				clean_premises = clean_premises[:max_checking_pos]
				corrupt_premises = corrupt_premises[:max_checking_pos]
			if len(clean_premises) != len(corrupt_premises):
				return False
			return all(
				relax_equal_token(c, r) 
				for c, r in zip(clean_premises, corrupt_premises)
			)

		# Check all steps: 0 - first_use_idx (inclusive)
		for i in range(first_use_idx+1):
			clean_step = clean_chain[i]
			corrupt_step = corrupt_chain[i]

			if i == first_use_idx:
				# last step 
				# Premises relax-equal until first time premise was used 
				if target_fact_conclusion not in clean_step['used_premises']:
					return False
				
				checking_pos = clean_step['used_premises'].index(target_fact_conclusion) 
				if not relax_equal_premises(
					clean_step["used_premises"], 
					corrupt_step["used_premises"],
					max_checking_pos=checking_pos+1
				):
					return False
				 
				# if first_use_idx >= 1:
				# 	print(clean_chain)
				# 	print(corrupt_chain)
				# print('- reasoning chain check at ', first_use_idx)
				out_info['first_use_rs_step_idx'] = first_use_idx
				out_info['premise_stop_pos'] = checking_pos
				break 

			# Premises relax-equal
			if not relax_equal_premises(
				clean_step["used_premises"], 
				corrupt_step["used_premises"]
			):
				return False

			# used same rule
			if clean_step["rule_id"] != corrupt_step["rule_id"]:
				return False

			# Conclusion relax-equal
			if not relax_equal_token(
				clean_step["derived"], 
				corrupt_step["derived"]
			):
				return False

		return True
	
	premise_checking_diff_infor = {}
	if not validate_structure(clean_chain=chain, corrupt_chain=corrupt_chain, 
						   target_fact_conclusion=target_fact.conclusion,
						   corrupt_replacement=corrupt_replacement_fact,
						   out_info = premise_checking_diff_infor):
		return None
	 
	def tag_position_of_causal_relation(
		prompt: str,
		target_fact_conclusion: str,
		clean_chain: list[dict] 
	):
		"""
		Tag all span positions of target_fact_conclusion in prompt,
		from begin to first time using premise (inclusive).
		
		Returns: list of (start, end) char positions in prompt string.
		Last span logit diff (premise selection token).
		
		"""
		# tag the causal span which affect to the using of premise selection 
		# which will be used for activation patching. Note that, the logits diff 
		# will be computed at the last token (e.g., bellow case is I). 
		# Return: list of span position e.g., [(47, 56), (394,395), (437,438)]
		#
		# this is an example case:   
		# CORRUPT TYPE: premise_selection |  I => Y
		# 
		# --- CLEAN PROMPT ---
		# ### Given list of facts and rules:
		# # (Rule1): (((I is true)))
		# ...
		# KB = {(((I))), L, A}
		# => F(KB['L'], Rule7) => `H`
		# KB = {(((I))), L, A, H}
		# => F(KB['I ...
		
		
		first_use_step = None
		for step in clean_chain:
			if target_fact_conclusion in step["used_premises"]:
				first_use_step = step
				break

		if first_use_step is None:
			return []

		spans = []

		# find target_fact_conclusion 
		fact_str = f"Rule{target_fact.id}):"
		fact_content = [e.split(":")[-1].strip() for e in prompt.split("\n") if fact_str in e][0]
		fact_start = prompt.index(fact_content)
		spans.append((fact_start, fact_start+len(fact_content)))

		# Find the first reasoning step using corrupted premise 
		premises_str = ", ".join([f"'{p}'" for p in first_use_step["used_premises"]])
		anchor = f"F(KB[{premises_str}], Rule{first_use_step['rule_id']})"

		anchor_pos = prompt.find(anchor)
		if anchor_pos == -1:
			return []

		end_of_step = prompt.find('\n', anchor_pos)
		if end_of_step == -1:
			end_of_step = len(prompt)
 
		start_reasoning_pos = prompt.index("# (Answer):") + len("# (Answer): Start from the object mentioned in the question: C")
		prompt_until_step = prompt[start_reasoning_pos:end_of_step] # limit to ending of this reasoning step 

		# Tag all occurrences of target_fact_conclusion
		_KB_REGION = re.compile(
			r"KB\s*=\s*\{(?P<set>[^}]*)\}"   # KB = {...}
			r"|KB\[(?P<idx>[^\]]*)\]"        # KB[...]  vd: KB['R'], KB['E', 'R'], KB["R"]
		)

		def find_premise_in_kb(premise: str, text: str):
			sym = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(premise) + r"(?![A-Za-z0-9_])")
			for region in _KB_REGION.finditer(text):
				g = "set" if region.group("set") is not None else "idx"
				yield from sym.finditer(text, region.start(g), region.end(g))
				
		for match in find_premise_in_kb(target_fact_conclusion, prompt_until_step):
			spans.append((match.start()+start_reasoning_pos, match.end()+start_reasoning_pos))

		return spans

	
	# tag all causality span 
	clean_prompt = format_problem(
		rules, question,
		chain, 'True',
		include_chain=True
	)
	spans = tag_position_of_causal_relation(
		clean_prompt,
		target_fact.conclusion,
		chain)
	
	return corrupt_rules, corrupt_chain, corrupt_answer, f"removed_fact_{target_fact.conclusion} => {corrupt_replacement_fact}", spans, premise_checking_diff_infor['first_use_rs_step_idx']

def premise_selection_termination(
	rules: list[Rule],
	clean_chain: list[dict], 
	question: str
) -> Optional[tuple[list[Rule], list[dict], bool, str]]:
	"""
	Corrupt Type 2: Change rule condition
	- Choose wrong rule ID
	-> if clean chain use Rule_k, corrupt can not use Rule_k
	"""
	if not clean_chain:
		return None
	
	# S1. choose 1 step [using single premise selection] in chain to corrupt rule
	for i, c in enumerate(clean_chain):
		if c['derived'] == question:
			target_step = c
			if len(target_step['used_premises']) == 1:
				break 
		if i == len(clean_chain) - 1: 
			# can not choose any single rule
			return None 
	target_rule_id = target_step["rule_id"]
	
	all_letters = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
	used_letters = {r.conclusion for r in rules}
	used_rule_ids_in_chain = {c['rule_id'] for c in clean_chain}
	unused = list(all_letters - used_letters - set(target_step["used_premises"]))

	# if there is any single conditional rule shared with `target rule` => broken.
	ruleids_shared_premise = {r.id for r in rules if len(r.premises) == 1 and \
	                          r.premises[0] == target_step['used_premises'][0] and \
								r.id != target_step['rule_id'] }
	if len(ruleids_shared_premise) > 0:
		return None
	
	if not unused:
		return None
	
	# S2. select [a random unused rule having two premises] to modify 
	# S3. broken the chain by breaking the conclusion of target rule 
	corrupt_rules = copy.deepcopy(rules)
	new_premise = None
	old_premise = None
	target_rule = None
	for r in corrupt_rules:
		if r.id == target_rule_id and not r.is_fact:
			target_rule = r

			# S2. select [a random unused rule having two premises AND have not used] to modify 
			# conclusion = conclusion of target rule 
			# premises = [premise of target rule + 1 premise in KB snapshot]
			for i in range(30):
				second_broken_rule = random.choice(corrupt_rules)
				if len(second_broken_rule.premises) == 2 and second_broken_rule.id not in used_rule_ids_in_chain:
					additional_premise = random.choice(list(set(target_step["kb_snapshot"])-set(r.premises)))
					second_broken_rule.premises = r.premises + [additional_premise]
					second_broken_rule.conclusion = r.conclusion
 
					break
				if i == 29:
					return None 
				
			# S3.  
			# breaking the conclusion of target rule 
			new_premise = random.choice(unused) 
			# r.conclusion = new_premise
			r.premises = [new_premise]
				
			break 
	
	corrupt_answer, corrupt_chain = forward_chain(corrupt_rules, question)
	if len(corrupt_chain) == 0:
		return None 

	# verify the corrupt run is acceptable or not
	# ensure that the strucutre is the same 
	first_use_rs_step_idx = None
	for idx_rs_step, corrupt_step in enumerate(corrupt_chain):
		if idx_rs_step >= len(clean_chain):
			return None
		
		if second_broken_rule.id == corrupt_step["rule_id"]:
			# shared the first premise 
			if corrupt_step['used_premises'][0] != clean_chain[idx_rs_step]['used_premises'][0]:
				return None
			
			# verify the different in number of retrival premise 
			if len (corrupt_step['used_premises']) == len(clean_chain[idx_rs_step]['used_premises']):
				return None
			

			first_use_rs_step_idx = idx_rs_step
			break 
		
		# ensure that all middle reasoning step is equal 
		if corrupt_step != clean_chain[idx_rs_step]:
			return None
		
		# corrupt chain do not use second_broken_rule 
		# having some problems when run solver  
		if idx_rs_step == len(clean_chain) - 1:
			return None 

	def tag_position_of_causal_relation(
		prompt: str,
		target_rule: Rule,
		second_modified_rule: Rule,
		clean_chain: list[dict],
		first_use_rs_step_idx,
	):
		"""
		Tag all span positions of target_fact_conclusion in prompt.
		
		Returns: list of (start, end) char positions in prompt string.
		Last span logit diff (premise selection token).
		
		"""
		# tag the causal span which affect to the using of premise selection 
		# which will be used for activation patching. Note that, the logits diff 
		# will be computed at the last token (e.g., bellow case is I). 
		# Return: list of span position e.g., [(47, 56), (394,395), (437,438)]
		#
		# this is an example case:   
		# CORRUPT TYPE: premise_selection |  I => Y
		# 
		# --- CLEAN PROMPT ---
		# ### Given list of facts and rules:
		# # (Rule1): (((I is true)))
		# ...
		# KB = {(((I))), L, A}
		# => F(KB['L'], Rule7) => `H`
		# KB = {(((I))), L, A, H}
		# => F(KB['I ...
		
		
		first_use_step = None
		for idx, step in enumerate(clean_chain):
			if idx == first_use_rs_step_idx:
				first_use_step = step
				break

		if first_use_step is None:
			return []

		spans = []

		# find target_fact_conclusion
		fact_str = f"Rule{target_rule.id}):"
		fact_content1 = [e.strip() for e in prompt.split("\n") if fact_str in e][0]
		fact_start1 = prompt.index(fact_content1)

		fact_str = f"Rule{second_modified_rule.id}):"
		fact_content2 = [e.strip() for e in prompt.split("\n") if fact_str in e][0]
		fact_start2 = prompt.index(fact_content2)
		
		if target_rule.id < second_modified_rule.id:
			spans.append((fact_start1, fact_start1+len(fact_content1)))
			spans.append((fact_start2, fact_start2+len(fact_content2)))
		else:
			spans.append((fact_start2, fact_start2+len(fact_content2)))
			spans.append((fact_start1, fact_start1+len(fact_content1)))

		# Find the first reasoning step using corrupted premise 
		premises_str = ", ".join([f"'{p}'" for p in first_use_step["used_premises"]])
		anchor = f"F(KB[{premises_str}], Rule{first_use_step['rule_id']}"

		anchor_pos = prompt.find(anchor)
		if anchor_pos == -1:
			return []

		end_of_step = prompt.find(f" Rule{first_use_step['rule_id']}", anchor_pos)
		if end_of_step == -1:
			end_of_step = len(prompt)
 
		start_reasoning_pos = prompt.index("# (Answer):") + len("# (Answer): Start from the object mentioned in the question: C")
		prompt_until_step = prompt[start_reasoning_pos:end_of_step] # limit to ending of this reasoning step 

		# Tag all occurrences of target_fact_conclusion
		spans.append((end_of_step - len("'],"), end_of_step))
		
		return spans

	
	# tag all causality span 
	clean_prompt = format_problem(
		rules, question,
		clean_chain, 'True',
		include_chain=True
	)
	spans = tag_position_of_causal_relation(
		clean_prompt,
		target_rule,
		second_broken_rule,
		clean_chain,
		first_use_rs_step_idx)

	if len(spans) == 0:
		return None
	
	return corrupt_rules, corrupt_chain, corrupt_answer, f"blocked_rule_{target_rule_id}+{second_broken_rule.id}", spans, first_use_rs_step_idx


def corrupt_rs_caused_by_ps(
	rules: list[Rule],
	chain: list[dict], 
	question: str
) -> Optional[tuple[list[Rule], list[dict], bool, str]]:
	"""
	Corrupt Type 2: Change rule condition
	- Choose wrong rule ID
	-> if clean chain use Rule_k, corrupt can not use Rule_k
	"""
	if not chain:
		return None
	  
	corrupt_rules = copy.deepcopy(rules)
	new_premise = None
	old_premise = None
	target_rule = None

	corrupt_answer, corrupt_chain = forward_chain_dfs(corrupt_rules, question)
	if len(corrupt_chain) == 0:
		return None 

	# verify the corrupt run is acceptable or not
	# ensure that the strucutre is the same 
	first_use_rs_step_idx = None
	for idx_rs_step, step in enumerate(chain):
		# miss alignment in prompts with Qwen models: Rule12 => Rule-1-2. 

		if idx_rs_step >= len(corrupt_chain):
			return None 
		corrupt_step = corrupt_chain[idx_rs_step]
		if corrupt_step['used_premises']!= step['used_premises']:
			if len (step['used_premises']) != len(corrupt_step['used_premises']):
				return None
			if corrupt_step['rule_id']== step['rule_id']:
				return None
			if len(step['used_premises']) > 1 or len(f"{step['rule_id']}") > 1 or len(f"{corrupt_step['rule_id']}") > 1:
				return None 
			
			if corrupt_step['rule_id'] != step['rule_id']:
				target_rule_id = step['rule_id']
				target_rule = [r for r in corrupt_rules if r.id == target_rule_id and not r.is_fact][0]
				corrupt_target_rule_id = corrupt_step['rule_id']
				old_premise = step['used_premises'][0]
				new_premise = corrupt_step['used_premises'][0]

				first_use_rs_step_idx = idx_rs_step
				break 

	if target_rule is None:
		return None

	def tag_position_of_causal_relation(
		prompt: str,
		target_rule: Rule,
		clean_chain: list[dict],
		target_modified_premise: str,
	):
		first_use_step = None
		for step in clean_chain:
			if target_rule.id == step["rule_id"]:
				first_use_step = step
				break

		if first_use_step is None:
			return []

		spans = []

		# Find the first reasoning step using corrupted premise 
		premises_str = ", ".join([f"'{p}'" for p in first_use_step["used_premises"]])
		anchor = f"F(KB[{premises_str}], Rule{first_use_step['rule_id']}"

		anchor_pos = prompt.find(anchor)
		if anchor_pos == -1:
			return []

		end_of_step = prompt.find(')', anchor_pos)
		if end_of_step == -1:
			end_of_step = len(prompt)

		premise_selection_pos = prompt.find(premises_str, anchor_pos)

		spans.append((premise_selection_pos + 1, premise_selection_pos + 1 + len(premises_str) - 2))			# selected premise
		spans.append((end_of_step - len(f"{target_rule.id}"), end_of_step)) 	# for rule id 
		
		return spans

	
	# tag all causality span 
	clean_prompt = format_problem(
		rules, question,
		chain, 'True',
		include_chain=True
	)
	spans = tag_position_of_causal_relation(
		clean_prompt,
		target_rule,
		chain,
		target_modified_premise=old_premise)
	
	help = f"inferred_by_rule_{target_rule_id}: {old_premise}->{new_premise}"

	return corrupt_rules, corrupt_chain, corrupt_answer, \
		 	help, \
			spans, first_use_rs_step_idx


def corrupt_rule_selection(
	rules: list[Rule],
	chain: list[dict], 
	question: str,
	causal_by_rule_content_only=True,
	causal_by_selected_premise=False,
) -> Optional[tuple[list[Rule], list[dict], bool, str]]:
	"""
	Corrupt Type 2: Change rule condition
	- Choose wrong rule ID
	-> if clean chain use Rule_k, corrupt can not use Rule_k
	"""
	if not chain:
		return None
	
	# choose 1 step in chain to corrupt rule
	target_step = random.choice(chain)
	target_rule_id = target_step["rule_id"]

	if causal_by_rule_content_only:
		# find another rule candidates set to change the content 
		used_rule_ids = [e['rule_id'] for e in chain]
		unused_candidate_rule_ids = [r.id for r in rules if r.id not in set(used_rule_ids) and \
						not r.is_fact and r.id < target_rule_id and \
							len(r.premises) == len(target_step['used_premises'])]
		if len(unused_candidate_rule_ids) == 0:
			return None
	
	all_letters = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
	used_letters = {r.conclusion for r in rules}
	unused = list(all_letters - used_letters - set(target_step["used_premises"]))
	
	if not unused:
		return None
	
	corrupt_rules = copy.deepcopy(rules)
	new_premise = None
	old_premise = None
	target_rule = [r for r in corrupt_rules if r.id == target_rule_id and not r.is_fact][0]
	preceding_target_rule = None
	rand_idx = None

	if causal_by_rule_content_only:
		# change condition of a second random target rule (which appeared before) from candidates
		rand_rid_2 = random.choice(unused_candidate_rule_ids)

		for r in corrupt_rules: 
			if r.id == rand_rid_2:
				r.premises = target_rule.premises+[]
				r.conclusion = target_rule.conclusion
				preceding_target_rule = r
				break 



	for r in corrupt_rules:
		if r.id == target_rule_id and not r.is_fact:
			# change condition of target rule
			target_rule = r
			# Add 1 premise not in KB 
			count_premises = len(r.premises)
			if count_premises > 1:
				rand_idx = random.randint(0, count_premises-1)
			else:
				rand_idx = 0
			new_premise = random.choice(unused)
			old_premise = r.premises[rand_idx]
			r.premises[rand_idx] = new_premise
			break
	
	corrupt_answer, corrupt_chain = forward_chain(corrupt_rules, question)
	if len(corrupt_chain) == 0:
		return None 

	# verify the corrupt run is acceptable or not
	# ensure that the strucutre is the same 
	first_use_rs_step_idx = None
	for idx_rs_step, step in enumerate(chain):
		if target_rule.id == step["rule_id"]:
			# miss alignment in prompts with Qwen models: Rule12 => Rule-1-2. 
			if len(f"{target_rule.id}") > 1:
				return None 
			if idx_rs_step >= len(corrupt_chain):
				return None 
			
			if len(f"{corrupt_chain[idx_rs_step]['rule_id']}")>1:
				return None 

			if idx_rs_step >= len(corrupt_chain):
				return None
			if len (step['used_premises']) != len(corrupt_chain[idx_rs_step]['used_premises']):
				return None
			first_use_rs_step_idx = idx_rs_step
			break 

	def tag_position_of_causal_relation(
		prompt: str,
		target_rule: Rule,
		clean_chain: list[dict],
		target_modified_premise: str,
	):
		first_use_step = None
		for step in clean_chain:
			if target_rule.id == step["rule_id"]:
				first_use_step = step
				break

		if first_use_step is None:
			return []

		spans = []

		modified_rules = [preceding_target_rule, target_rule] if causal_by_rule_content_only else []
		for r in modified_rules:
			rule_id_str = f"Rule{r.id}):"
			rule_content = [e.strip() for e in prompt.split("\n") if rule_id_str in e][0]
			idx_rule_start = prompt.index(rule_content)
			spans.append((idx_rule_start, idx_rule_start+len(rule_content)))

		# Find the first reasoning step using corrupted premise 
		premises_str = ", ".join([f"'{p}'" for p in first_use_step["used_premises"]])
		anchor = f"F(KB[{premises_str}], Rule{first_use_step['rule_id']}"

		anchor_pos = prompt.find(anchor)
		if anchor_pos == -1:
			return []

		end_of_step = prompt.find(')', anchor_pos)
		if end_of_step == -1:
			end_of_step = len(prompt)
 
		# find target_fact_conclusion
		if causal_by_selected_premise:
			pattern = re.compile(
				r'(?<![A-Z])' + re.escape(target_modified_premise) + r'(?![A-Z])'
			)
			start_reasoning_pos = prompt.index("# (Answer):") + len("# (Answer): Start from the object mentioned in the question: C")
			prompt_until_step = prompt[start_reasoning_pos:end_of_step] # limit to ending of this reasoning step 

			# Tag all occurrences of target_fact_conclusion
			for match in pattern.finditer(prompt_until_step):
				spans.append((match.start()+start_reasoning_pos, match.end()+start_reasoning_pos))
			
		spans.append((end_of_step - len(f"{target_rule.id}"), end_of_step))
		
		return spans

	
	# tag all causality span 
	clean_prompt = format_problem(
		rules, question,
		chain, 'True',
		include_chain=True
	)
	spans = tag_position_of_causal_relation(
		clean_prompt,
		target_rule,
		chain,
		target_modified_premise=old_premise)
	
	help = ""
	if causal_by_rule_content_only:
		help = f"blocked_rule_{target_rule_id}: {old_premise}->{new_premise} | blocked_rule_{preceding_target_rule.id}: *->{preceding_target_rule.premises}"
	elif not causal_by_rule_content_only and causal_by_selected_premise:
		help = f"blocked_rule_{target_rule_id}: {old_premise}->{new_premise}"

	return corrupt_rules, corrupt_chain, corrupt_answer, \
		 	help, \
			spans, first_use_rs_step_idx


def corrupt_traversal_alg(
	rules: list[Rule],
	clean_chain: list[dict], 
	corrupt_chain: list[dict], 
	question: str):
	"""
	"""
	if not clean_chain or not corrupt_chain:
		return None
	 

	# verify the corrupt run is acceptable or not
	# ensure that the strucutre is the same 
	first_use_rs_step_idx = None
	different_premise_idx = None
	min_step = min(len(clean_chain), len(corrupt_chain))
	for idx_rs_step, (clean_step, corrupt_step) in enumerate(zip(clean_chain[:min_step], corrupt_chain[:min_step])):
		if  clean_step["rule_id"] == corrupt_step['rule_id'] and clean_step["used_premises"] == corrupt_step['used_premises']:
			continue 
		# if clean_step["rule_id"] != corrupt_step['rule_id']:
		# 	return None 
		for ii in range(len(clean_step['used_premises'])):
			if ii >= len(corrupt_step['used_premises']):
				break 
			different_premise_idx = ii
			old_premise = clean_step['used_premises'][ii]
			new_premise = corrupt_step['used_premises'][ii]
			if corrupt_step['used_premises'][ii] != clean_step['used_premises'][ii]:
				break 
		target_step = clean_step
		target_rule_id = target_step["rule_id"]
		first_use_rs_step_idx = idx_rs_step
		break 

	if first_use_rs_step_idx == None:
		return None

	def tag_position_of_causal_relation(
		prompt: str,
		target_rule: Rule,
		clean_chain: list[dict],
	):
		"""
		Tag all span positions of target_fact_conclusion in prompt.
		
		Returns: list of (start, end) char positions in prompt string.
		Last span logit diff (premise selection token).
		
		"""
		# tag the causal span which affect to the using of premise selection 
		# which will be used for activation patching. Note that, the logits diff 
		# will be computed at the last token (e.g., bellow case is I). 
		# Return: list of span position e.g., [(47, 56), (394,395), (437,438)]
		#
		# this is an example case:   
		# CORRUPT TYPE: premise_selection |  I => Y
		# 
		# --- CLEAN PROMPT ---
		# ### Given list of facts and rules:
		# # (Rule1): (((I is true)))
		# ...
		# KB = {(((I))), L, A}
		# => F(KB['L'], Rule7) => `H`
		# KB = {(((I))), L, A, H}
		# => F(KB['I ...
		
		
		first_use_step = None
		for step in clean_chain:
			if target_rule.id == step["rule_id"]:
				first_use_step = step
				break

		if first_use_step is None:
			return []

		spans = []

		# Find the first reasoning step using corrupted premise 
		premises_str = ", ".join([f"'{p}'" for p in first_use_step["used_premises"]])
		anchor = f"F(KB[{premises_str}], Rule{first_use_step['rule_id']}) =>" 

		anchor_pos = prompt.find(anchor)
		if anchor_pos == -1:
			return []

		end_of_step = anchor_pos+len("F(KB['A") if different_premise_idx == 0 else anchor_pos+len("F(KB['A', 'B") 

		# Tag last token 
		spans.append((end_of_step - 1, end_of_step))
		
		return spans

	
	# tag all causality span 
	clean_prompt = format_problem(
		rules, question,
		clean_chain, 'True',
		include_chain=True
	)
	target_rule = [r for r in rules if r.id == target_rule_id][0]
	spans = tag_position_of_causal_relation(
		clean_prompt,
		target_rule,
		clean_chain)
	
	
	return rules, corrupt_chain, "True", f"blocked_rule_{target_rule_id}, Alg change Premise selection:  {old_premise}->{new_premise}", spans, first_use_rs_step_idx



def corrupt_fact_derivation(
	rules: list[Rule],
	chain: list[dict], 
	question: str
) -> Optional[tuple[list[Rule], list[dict], bool, str]]:
	"""
	Corrupt Type 2: Change rule condition
	- Choose wrong rule ID
	-> if clean chain use Rule_k, corrupt can not use Rule_k
	"""
	if not chain:
		return None
	
	# choose 1 step in chain to corrupt rule
	target_step = random.choice(chain)
	target_rule_id = target_step["rule_id"]
	
	all_letters = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
	used_letters = {r.conclusion for r in rules}
	unused = list(all_letters - used_letters - set(target_step["used_premises"]))
	
	if not unused:
		return None
	
	corrupt_rules = copy.deepcopy(rules)
	new_premise = None
	old_premise = None
	target_rule = None
	for r in corrupt_rules:
		if r.id == target_rule_id and not r.is_fact:
			target_rule = r
			# use 1 premise not in KB  
			new_premise = random.choice(unused)
			old_premise = r.conclusion
			r.conclusion = new_premise
			break
	
	corrupt_answer, corrupt_chain = forward_chain(corrupt_rules, question)
	if len(corrupt_chain) == 0:
		return None 

	# verify the corrupt run is acceptable or not
	# ensure that the strucutre is the same 
	first_use_rs_step_idx = None
	for idx_rs_step, step in enumerate(chain):
		if target_rule.id == step["rule_id"]:
			if idx_rs_step >= len(corrupt_chain):
				return None 

			first_use_rs_step_idx = idx_rs_step
			break 

	def tag_position_of_causal_relation(
		prompt: str,
		target_rule: Rule,
		clean_chain: list[dict],
		target_modified_premise: str,
	):
		"""
		Tag all span positions of target_fact_conclusion in prompt.
		
		Returns: list of (start, end) char positions in prompt string.
		Last span logit diff (premise selection token).
		
		"""
		# tag the causal span which affect to the using of premise selection 
		# which will be used for activation patching. Note that, the logits diff 
		# will be computed at the last token (e.g., bellow case is I). 
		# Return: list of span position e.g., [(47, 56), (394,395), (437,438)]
		#
		# this is an example case:   
		# CORRUPT TYPE: premise_selection |  I => Y
		# 
		# --- CLEAN PROMPT ---
		# ### Given list of facts and rules:
		# # (Rule1): (((I is true)))
		# ...
		# KB = {(((I))), L, A}
		# => F(KB['L'], Rule7) => `H`
		# KB = {(((I))), L, A, H}
		# => F(KB['I ...
		
		
		first_use_step = None
		for step in clean_chain:
			if target_rule.id == step["rule_id"]:
				first_use_step = step
				break

		if first_use_step is None:
			return []

		spans = []

		# find target_fact_conclusion
		fact_str = f"Rule{target_rule.id}):"
		fact_content = [e.strip() for e in prompt.split("\n") if fact_str in e][0]
		fact_start = prompt.index(fact_content)
		spans.append((fact_start, fact_start+len(fact_content)))

		# Find the first reasoning step using corrupted premise 
		premises_str = ", ".join([f"'{p}'" for p in first_use_step["used_premises"]])
		anchor = f"F(KB[{premises_str}], Rule{first_use_step['rule_id']}) => `{old_premise}"

		anchor_pos = prompt.find(anchor)
		if anchor_pos == -1:
			return []

		end_of_step = anchor_pos+len(anchor)

		# Tag last token 
		spans.append((end_of_step - 1, end_of_step))
		
		return spans

	
	# tag all causality span 
	clean_prompt = format_problem(
		rules, question,
		chain, 'True',
		include_chain=True
	)
	spans = tag_position_of_causal_relation(
		clean_prompt,
		target_rule,
		chain,
		target_modified_premise=old_premise)
	
	
	return corrupt_rules, corrupt_chain, corrupt_answer, f"blocked_rule_{target_rule_id}, fact derivation:  {old_premise}->{new_premise}", spans, first_use_rs_step_idx


def corrupt_rule_conclusion(
	rules: list[Rule],
	chain: list[dict],
	question: str
) -> Optional[tuple[list[Rule], list[dict], bool, str]]:
	"""
	Corrupt Type 3: Redirect conclusion of rule in chain
	-> Intermediate result wrong => downstream reasoning  wrong
	"""
	if len(chain) < 2:
		return None
	
	# Choose a step that is not the final one (to keep a downstream effect)
	target_step = random.choice(chain[:-1])
	target_rule_id = target_step["rule_id"]
	
	all_letters = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
	used_letters = {r.conclusion for r in rules}
	unused = list(all_letters - used_letters)
	
	if not unused:
		return None
	
	corrupt_rules = copy.deepcopy(rules)
	for r in corrupt_rules:
		if r.id == target_rule_id:
			original_conclusion = r.conclusion
			r.conclusion = random.choice(unused)
			# Update rules that use original_conclusion as premise
			for r2 in corrupt_rules:
				if original_conclusion in r2.premises:
					r2.premises = [
						r.conclusion if p == original_conclusion else p 
						for p in r2.premises
					]
			break
	
	corrupt_answer, corrupt_chain = forward_chain(corrupt_rules, question)
	
	return corrupt_rules, corrupt_chain, corrupt_answer, f"redirected_rule_{target_rule_id}", [], 0

# ---------------
# Main synthesizer
def synthesize_patch_pair(
	demos: list[LogicProblem],
	target: LogicProblem,
	i_trial: int,
	corrupt_type: str = "premise_selection",
	solver=None,
	**kwargs
) -> Optional[PatchPair]:
	"""
	choose (clean, corrupt) with shared demonstrations.
	Only corrupt TARGET, keep clean demos.
	"""
	# Build demonstrations  
	demo_str = ""
	for demo in demos:
		demo_str += format_problem(
			demo.rules, demo.question, 
			demo.reasoning_chain, demo.answer
		) + "\n-------\n"
	
	# Format clean target
	clean_target_str = format_problem(
		target.rules, target.question,
		target.reasoning_chain, target.answer,
		include_chain=True  # Model need to predict 
	)
	clean_prompt = demo_str + clean_target_str
	
	# Make corrupt version of target
	result = None
	if corrupt_type == "premise_selection":
		result = corrupt_premise_selection(
			target.rules, target.reasoning_chain, target.question
		)
	elif corrupt_type == "premise_selection_termination":
		result = premise_selection_termination(
			target.rules, target.reasoning_chain, target.question
		)
	elif corrupt_type == "rule_selection":
		result = corrupt_rule_selection(
			target.rules, target.reasoning_chain, target.question
		)
	elif corrupt_type == "rs_caused_by_ps":
		result = corrupt_rs_caused_by_ps(
			target.rules, target.reasoning_chain, target.question,
		)
	elif corrupt_type == "fact_derivation":
		result = corrupt_fact_derivation(
			target.rules, target.reasoning_chain, target.question
		)
	elif corrupt_type == "traversal_alg":
		corrupt_demon_str=kwargs.get('corrupt_demon_str')

		# Build demonstrations  
		demo_corrupt_str = ""
		for corrup_1_demo_str in corrupt_demon_str:
			demo_corrupt_str += corrup_1_demo_str + "\n-------\n"
		 
		answer, corrupt_reasoning_chain = solver(target.rules, target.question)
		result = corrupt_traversal_alg(
			target.rules, clean_chain=target.reasoning_chain, question=target.question, 
			corrupt_chain=corrupt_reasoning_chain
		)
	
	if result is None:
		return None
	
	corrupt_rules, corrupt_chain, corrupt_answer, corrupt_detail, spans, first_use_rs_step_idx = result
	spans = [(e[0]+len(demo_str), e[1]+len(demo_str)) for e in spans]
	
	# Only keep pairs having clean_answer != corrupt_answer
	# -> Ensure meaning of logits diff  
	# if corrupt_answer == target.answer:
	# 	return None
	
	corrupt_target_str = format_problem(
		corrupt_rules, target.question,
		corrupt_chain, corrupt_answer,
		include_chain=True
	)
	corrupt_prompt = (demo_str if corrupt_type != "traversal_alg" else demo_corrupt_str) + corrupt_target_str
	
	return PatchPair(
		id=i_trial,
		clean=clean_prompt,
		corrupt=corrupt_prompt,
		corrupt_type=corrupt_type,
		clean_answer=str(target.answer),
		corrupt_answer=str(corrupt_answer),
		corrupted_subtask=corrupt_detail,
		key_token_positions={'causal_spans': spans[:-1], 'logit_diff_spans': spans[-1:], 'first_use_rs_step_idx': first_use_rs_step_idx}  # populate after tokenize
	)

# Random problem generator  
def generate_random_problem(
	n_rules: int = 8,
	n_facts: int = 3,
	letters: str = "ABCDEFGHIJKLMNOPQRSTUVW", # ABCDEFGHIJKLMNOPQRSTUVWXYZ
	solver=None,
) -> Optional[LogicProblem]:
	"""Generate random solvable logic problem."""
	letters = list(letters)
	rules = []
	rule_id = 1
	
	fact_letters = random.sample(letters, n_facts)

	# Add inference rules
	available = list(letters)
	for _ in range(n_rules):
		n_premises = random.randint(1, 2)
		premises = random.sample(available, min(n_premises, len(available)))
		conclusion = random.choice(available)
		if conclusion not in premises:
			rules.append(Rule(
				id=rule_id, 
				premises=premises, 
				conclusion=conclusion
			))
			rule_id += 1
	
	# Add facts
	for fl in fact_letters:
		rules.append(Rule(id=rule_id, premises=[], conclusion=fl, is_fact=True))
		rule_id += 1

	# Pick a question that is solvable (answer=True)
	answer, chain = False, []
	question = None
	
	candidate_questions = [e for e in letters if e not in fact_letters]
	if solver is None:
		solver = forward_chain 
	for candidate in random.sample(candidate_questions, len(candidate_questions)):
		ans, ch = solver(rules, candidate)
		if ans and len(ch) >= 2:  #  At least 2 steps  
			answer, chain, question = ans, ch, candidate
			break
	
	if question is None:
		return None
	
	return LogicProblem(
		rules=rules,
		question=question,
		answer=answer,
		reasoning_chain=chain
	)
def generate_cc_pair_for_cma(corrupt_type, output_folder="./data/D_pair/symbv1/", COUNT_TRIAL=50):
	ctype = corrupt_type
	if True: # check path file exists or not 

		 
		stats_idx_rs_steps = {}
		LIMIT_PER_TYPE = int(COUNT_TRIAL*1.5 / 4)
		all_samples = []
		for i_trial in range(int(COUNT_TRIAL*1.5)):

			# Generate 2 demos + 1 target
			demos = []
			corrupt_demos_str = []
			while len(demos) < 2:
				prob = generate_random_problem(
					solver=forward_chain_dfs if ctype =='traversal_alg' else None)
					# solver=forward_chain_bfs_dfs_hybrid if ctype =='traversal_alg' else None)
				if prob is None:
					continue
				if len(prob.reasoning_chain) < 4:
					continue

				if ctype =='traversal_alg':
					ans, corrup_chain = forward_chain_bfs(prob.rules, prob.question) 
					clean_demon_str = format_problem(
						prob.rules, prob.question, 
						prob.reasoning_chain, prob.answer,
						include_chain=True,
					) 
					corrupt_demon_str = format_problem(
						prob.rules, prob.question, 
						corrup_chain, prob.answer,
						include_chain=True
					) 
								
					if  len(clean_demon_str) == len(corrupt_demon_str) and corrupt_demon_str != clean_demon_str:
						demos.append(prob)
						corrupt_demos_str.append(corrupt_demon_str)
				else:
					demos.append(prob)

			# Create pairs for each corrupt type
			# for ctype in ["premise_selection", "rule_selection", "rule_conclusion"][:1]:
			for i in range(1500):

				target = None
				while target is None:
					# n_rules = random.randint(12,17)
					# n_facts = random.randint(3,6)
					(n_rules, n_facts) = random.choice([(8,3), (12,4), (13,4), (15,6), (16,6), (18,6), (17,6)][-4 if ctype =='traversal_alg' else 0:])
					target = generate_random_problem(n_rules=n_rules,n_facts=n_facts,
									  solver=forward_chain_dfs if ctype =='traversal_alg' else None)
									#   solver=forward_chain_bfs_dfs_hybrid if ctype =='traversal_alg' else None)
				
				pair = synthesize_patch_pair(demos, target, i_trial, corrupt_type=ctype, 
								 corrupt_demon_str=corrupt_demos_str,
								 solver=forward_chain_bfs)
				
				if pair:
					causal_spans = pair.key_token_positions['causal_spans']
					logit_diff_spans = pair.key_token_positions['logit_diff_spans']
					ending_pos = logit_diff_spans[-1][-1]
					first_use_rs_step_idx = pair.key_token_positions['first_use_rs_step_idx']
					if first_use_rs_step_idx not in stats_idx_rs_steps:
						stats_idx_rs_steps[first_use_rs_step_idx] = 1

					if stats_idx_rs_steps[first_use_rs_step_idx] > LIMIT_PER_TYPE:
						# avoid bias on too small first_use_rs_step_idx
						continue

					stats_idx_rs_steps[first_use_rs_step_idx] += 1

					print(f"\n{'='*60}")
					print(f"CORRUPT TYPE: {ctype} | {pair.corrupted_subtask}")
					print(f"Clean answer: {pair.clean_answer} | Corrupt answer: {pair.corrupt_answer}")
					print(f"\n--- CLEAN PROMPT ---")
					print(pair.clean[:ending_pos])
					print(f"\n--- CORRUPT PROMPT ---")
					print(pair.corrupt[:ending_pos])
					all_samples.append({
						'demos': demos,
						'target': target,
						'corrupt_type': ctype,
						'clean-corrupt-pair': pair
					})
					break 

		# only patching the positions of premise+rule token - ignore patching structure token 
		if ctype =='traversal_alg':
			for idx in range(len(all_samples)):
				clean_p = all_samples[idx]['clean-corrupt-pair'].clean
				corrupt_p = all_samples[idx]['clean-corrupt-pair'].corrupt
				position_ending_check = all_samples[idx]['clean-corrupt-pair'].key_token_positions ['logit_diff_spans'][0][0] # first span and start position 
				segments = find_replacement_segments(clean_p[:position_ending_check], corrupt_p[:position_ending_check])
				all_samples[idx]['clean-corrupt-pair'].key_token_positions['causal_spans'] = all_samples[idx]['clean-corrupt-pair'].key_token_positions['causal_spans'] + segments

			filter_samples =  []
			for e in all_samples:
				valid_sample = True
				for (start, end) in e['clean-corrupt-pair'].key_token_positions['causal_spans']:
					if end - start  > 1:
						valid_sample = False
						break 
				if valid_sample:
					e['clean-corrupt-pair'].id = len(filter_samples)
					filter_samples.append(e)
		else:
			filter_samples = all_samples

		filter_samples = filter_samples[:COUNT_TRIAL]
		json.dump(filter_samples, open(f'{output_folder}/clean_corrupt_prompt_lr_cma_{ctype}.json', 'wt'), default=vars, indent=1)

def generate_cc_pair_for_cma_at_previous_tok(corrupt_type="premise_selection", output_folder="./data/D_pair/symbv1/"):
	for model_name in [ "Qwen/Qwen3-8B",  "Qwen/Qwen3-4B", "Qwen/Qwen3-32B","meta-llama/Llama-3.1-8B-Instruct", "microsoft/phi-4" , 'Qwen/Qwen3-30B-A3B']: 
		print(model_name)
		model_name_id  = model_name.split("/")[-1]
		tokenizer = AutoTokenizer.from_pretrained(model_name)
		all_samples = json.load(open(f'{output_folder}/clean_corrupt_prompt_lr_cma_{corrupt_type}.json'))
		for idx in range(len(all_samples)):
			clean_prompt_string = all_samples[idx]['clean-corrupt-pair']['clean']
			end_clean_prompt_pos = all_samples[idx]['clean-corrupt-pair']['key_token_positions']['logit_diff_spans'][-1][-1] # take the first token of checking logits point 
			clean_prompt_string = clean_prompt_string[:end_clean_prompt_pos].strip()

			inputs = tokenizer([clean_prompt_string], return_tensors='pt', return_offsets_mapping=True)

			# Get the original text for the 1 token before last token
			start, end = inputs["offset_mapping"][0][-2] 
			all_samples[idx]['clean-corrupt-pair']['key_token_positions']['causal_spans'] = [[int(start.item()), int(end.item())]]
			if idx < 10000:
				print(idx)
				print('context', clean_prompt_string[-10:])
				print('patch_tok', clean_prompt_string[start: end])
				print('check_diff_tok', tokenizer.decode(inputs.input_ids[0][-1]))
				print('--'*10)

		json.dump(all_samples, open(f'{output_folder}/{model_name_id}_clean_corrupt_prompt_lr_cma_previous_tok_{corrupt_type}.json', 'wt'), default=vars, indent=1)

def reverse_cc_pair_for_cma(corrupt_type="premise_selection", output_folder="./data/D_pair/symbv1/"):
	all_samples = json.load(open(f'{output_folder}/clean_corrupt_prompt_lr_cma_{corrupt_type}.json'))

	corrupt_type_reverse = corrupt_type + "_reverse"
	for idx in range(len(all_samples)):
		clean_p = all_samples[idx]['clean-corrupt-pair']['clean']
		corrupt_p = all_samples[idx]['clean-corrupt-pair']['corrupt']
		all_samples[idx]['clean-corrupt-pair']['clean'] = corrupt_p
		all_samples[idx]['clean-corrupt-pair']['corrupt'] = clean_p
	json.dump(all_samples, open(f'{output_folder}/clean_corrupt_prompt_lr_cma_{corrupt_type_reverse}.json', 'wt'), default=vars, indent=1)

def find_replacement_segments(string_a, string_b):
	"""
	find_replacement_segments
	
	Returns:
		list:   tuple (start_pos, end_pos, old_substring, new_substring)
	"""
	if len(string_a) != len(string_b):
		print(f"[err] two string check replacement should have same length but it is not \n{string_a}\n{string_b}")
		return []
	
	segments = []
	start = None
	
	for i in range(len(string_a)):
		if string_a[i] != string_b[i]:
			if start is None:
				start = i
		else:
			if start is not None:
				segments.append((
					start, 
					i
				))
				start = None
	
	# diff until end of string 
	if start is not None:
		segments.append((
			start,
			len(string_a)
		))
	
	return segments
def find_causal_position_in_cc_pair_for_cma(corrupt_type="premise_selection", output_folder="./data/D_pair/symbv1/"):
	all_samples = json.load(open(f'{output_folder}/clean_corrupt_prompt_lr_cma_{corrupt_type}.json'))

	corrupt_type_reverse = corrupt_type + "_addreplacement"
	for idx in range(len(all_samples)):
		clean_p = all_samples[idx]['clean-corrupt-pair']['clean']
		corrupt_p = all_samples[idx]['clean-corrupt-pair']['corrupt'] 
		position_ending_check = all_samples[idx]['clean-corrupt-pair']['key_token_positions'] ['logit_diff_spans'][0][0] # first span and start position 
		segments = find_replacement_segments(clean_p[:position_ending_check], corrupt_p[:position_ending_check])
		all_samples[idx]['clean-corrupt-pair']['key_token_positions']['causal_spans'] = all_samples[idx]['clean-corrupt-pair']['key_token_positions']['causal_spans'] + segments
 
	json.dump(all_samples, open(f'{output_folder}/clean_corrupt_prompt_lr_cma_{corrupt_type_reverse}.json', 'wt'), default=vars, indent=1)
	generate_cc_pair_for_cma_at_previous_tok(corrupt_type_reverse, output_folder=output_folder)


# --------------------
# Reformat prompt
"""
convert_reasoning_prompt.py
============================
Convert the format of the "reasoning chain" in a structured reasoning prompt
(from symbolic form: KB = {...} / => F(KB[...], RuleN) => `X` / Validate(...))
to a new format (e.g., natural CoT), WHILE:

  1. Keeping the full input section of the prompt unchanged (rule list, facts, question)
     -- only the reasoning-chain section is rewritten.
  2. Recomputing `causal_spans` and `logit_diff_spans` (character offsets)
     after the text length changes due to the format conversion.

Architecture:
  parse_block()   -> split a block (between two "-------" markers) into:
                      - header (rules/facts/question): KEEP UNCHANGED
                      - list of "step" entries (premises, rule_id, derived): original offsets
                      - final validate line (question, answer): original offsets
  render_block()  -> rebuild the text using the user-provided template while generating a
                      mapping list: (old_start, old_end, new_start, new_end)
                      for all semantically meaningful tokens (premise letters, rule ids,
                      derived letters, question, answer, and the unchanged header).
  remap_span()    -> given an old offset span (e.g., causal_spans[i]), find the token that
                      contains it in the mapping and interpolate the corresponding new offset.

Important notes
-----------------
* `header` (the Rule/Fact/Question listing section) is treated as one unchanged block
  -> its mapping is a single large entry, and any offset inside it is shifted by the block's
  total offset difference without changing relative positions. This keeps causal_spans
  anchored correctly in the rule listing area (e.g., "Rule2" in "# (Rule2): If R then A").
* `causal_spans` / `logit_diff_spans` are computed on whichever text they belong to (clean or
  corrupt), and this must be known in advance because "clean" and "corrupt" may differ in
  several selected rules/premises (both in content and in length). The `convert_dataset_item`
  helper remaps from `clean` by default, but you may pass `spans_source="corrupt"` if the span
  set was computed on the corrupt text, or call `remap_span` manually with the appropriate
  mapping for each span when both span sets are mixed from different sources (common in activation
  patching when positions are needed in both clean and corrupt text).
* `first_use_rs_step_idx` remains unchanged because the number of reasoning steps (each applying
  one rule to derive one new fact) is invariant across the two formats; only the text rendering
  of each step changes, not the number of steps.
"""


SEP = "-------\n"

STEP_PAT = re.compile(
    r"KB = \{([^}]*)\}\n=> F\(KB(\[[^\]]*\],) Rule(\d+)\) => `([A-Za-z])`\n"
)
FINAL_PAT = re.compile(
    r"KB = \{([^}]*)\}\n=> Validate\(KB, Question=`([A-Za-z])`\) = (True|False)\."
)


def _parse_fact_list(text: str, base_offset: int) -> List[Dict]:
    """Parse a fact list WITHOUT quotes, e.g. 'R, B, T' -> [{letter,start,end}, ...]
    base_offset: absolute offset of the start of `text` in the original document."""
    facts = []
    for fm in re.finditer(r"[A-Za-z]+", text):
        facts.append({
            "letter": fm.group(0),
            "start": base_offset + fm.start(),
            "end": base_offset + fm.end(),
        })
    return facts


# --------------------------------------------------------------------------
# 1. PARSE
# --------------------------------------------------------------------------
def parse_block(block_text: str, block_offset: int) -> Dict:
	"""Parse one block and return absolute offsets relative to the original full text."""
	steps = []
	for m in STEP_PAT.finditer(block_text):
		kb_str = m.group(1)
		kb_facts = _parse_fact_list(kb_str, block_offset + m.start(1))
		premises_str = m.group(2)
		premises = []
		# for pm in re.finditer(r"'([A-Za-z])'", premises_str):
		# 	premises.append({
		# 		"letter": pm.group(1),
		# 		"start": block_offset + m.start(2) + pm.start(1),
		# 		"end": block_offset + m.start(2) + pm.end(1),
		# 	}) 
		for i_char, char in enumerate(list(premises_str)):
			premises.append({
				"letter": char,
				"start": block_offset + m.start(2) + i_char,
				"end": block_offset + m.start(2) + i_char + 1,
			}) 

		# syntaxes = []
		# for pm in re.finditer(r"'([A-Za-z])'", premises_str):
		# 	premises.append({
		# 		"letter": pm.group(1),
		# 		"start": block_offset + m.start(2) + pm.start(1),
		# 		"end": block_offset + m.start(2) + pm.end(1),
		# 	})
		steps.append({
			"full_start": block_offset + m.start(),
			"full_end": block_offset + m.end(),
			"kb_snapshot": {
				"start": block_offset + m.start(1),
				"end": block_offset + m.end(1),
				"facts": kb_facts,
			}, 
			"premises": premises,
			"rule_id": {
				"value": m.group(3),
				"start": block_offset + m.start(3),
				"end": block_offset + m.end(3),
			},
			"derived": {
				"value": m.group(4),
				"start": block_offset + m.start(4),
				"end": block_offset + m.end(4),
			},
		})

	fm = FINAL_PAT.search(block_text)
	final = None
	if fm:
		kb_str = fm.group(1)
		kb_facts = _parse_fact_list(kb_str, block_offset + fm.start(1))
		final = {
			"full_start": block_offset + fm.start(),
			"full_end": block_offset + fm.end(),
			"kb_snapshot": {
				"start": block_offset + fm.start(1),
				"end": block_offset + fm.end(1),
				"facts": kb_facts,
			},
			"question": {
				"value": fm.group(2),
				"start": block_offset + fm.start(2),
				"end": block_offset + fm.end(2),
			},
			"answer": {
				"value": fm.group(3),
				"start": block_offset + fm.start(3),
				"end": block_offset + fm.end(3),
			},
		}

	if steps:
		header_end = steps[0]["full_start"] - block_offset
	elif final:
		header_end = final["full_start"] - block_offset
	else:
		header_end = len(block_text)

	return {
		"header_text": block_text[:header_end],
		"header_start": block_offset,
		"header_end": block_offset + header_end,
		"steps": steps,
		"final": final,
	}


# --------------------------------------------------------------------------
# 2. RENDER (rewrite the block using the new template and generate offset mapping)
# --------------------------------------------------------------------------
def _premise_word(n: int) -> str:
    return "premise(s)"
    # return "premise" if n == 1 else "premises"


def render_block(parsed: Dict, step_template: str, final_template: str,
				new_offset: int) -> Tuple[str, List[Tuple[int, int, int, int]]]:
	"""
	step_template supports the following placeholders:
		{kb_snapshot}         -> e.g. "R, B, T"      (fact list, WITHOUT braces)
		{kb_snapshot_braced}  -> e.g. "{R, B, T}"     (convenient preset with braces)
		{premises}            -> e.g. "'R'" or "'P', 'E'"
		{premise_word}        -> premise(s)
		{rule}                -> e.g. "Rule3"
		{derived}             -> e.g. "`A`"
	final_template uses: {kb_snapshot} {kb_snapshot_braced} {question} {answer}

	Note: if your template includes literal curly braces { } as plain text (not placeholders),
	you must escape them as {{ }} because this is Python .format().
	A safer approach is to use the built-in {kb_snapshot_braced} instead of manually writing "{...}".
	"""
	mapping: List[Tuple[int, int, int, int]] = []
	parts: List[str] = []
	cur = new_offset

	# --- header: keep the content unchanged and only shift offsets ---
	header = parsed["header_text"]
	
	# parts.append(header)
	# mapping.append((parsed["header_start"], parsed["header_end"], cur, cur + len(header)))
	# cur += len(header)
	
	old_offset = parsed["header_start"]
	header_lines = header.split("\n")
	for i_ln, line in enumerate(header_lines):
		words_in_line = line.split(" ")
		for idx_, w in enumerate(words_in_line):
			parts.append(w)
			mapping.append((old_offset, old_offset+len(w), cur, cur + len(w)))
			cur += len(w)
			old_offset += len(w)
			if idx_ != len(words_in_line) -1:
				parts.append(" ")
				mapping.append((old_offset, old_offset+1, cur, cur + 1))
				cur += 1
				old_offset += 1

		if i_ln != len(header_lines) -1:
			parts.append("\n")
			mapping.append((old_offset, old_offset+1, cur, cur + 1))
			cur+=1 
			old_offset+=1

	# --- each reasoning step ---
	for step in parsed["steps"]:
		kb_facts = step["kb_snapshot"]["facts"]
		kb_str = ", ".join(f["letter"] for f in kb_facts)          # e.g. "R, B, T"
		kb_braced = "{" + kb_str + "}"                              # e.g. "{R, B, T}"
		premises_str = "".join(f"{p['letter']}" for p in step["premises"])
		rule_str = f"Rule{step['rule_id']['value']}"
		derived_str = f"`{step['derived']['value']}`"

		sentence = step_template.format(
			kb_snapshot=kb_str,
			kb_snapshot_braced=kb_braced,
			premises=premises_str,
			premise_word=_premise_word(len(step["premises"])),
			rule=rule_str,
			derived=derived_str,
		)
		sentence_full = sentence + "\n"

		# map each fact in the KB snapshot (if the template uses {kb_snapshot})
		if kb_facts and kb_str in sentence:
			kb_start_rel = sentence.index(kb_str)
			offset_in_kb = 0
			for f in kb_facts:
				idx = kb_str.index(f["letter"], offset_in_kb)
				nf_start = cur + kb_start_rel + idx
				mapping.append((f["start"], f["end"], nf_start, nf_start + len(f["letter"])))
				offset_in_kb = idx + len(f["letter"])

		if step["premises"]:
			p_start_rel = sentence.index(premises_str)
			offset_in_premises = 0
			for p in step["premises"]:
				# idx = premises_str.index(f"'{p['letter']}'", offset_in_premises)
				np_start = cur + p_start_rel + offset_in_premises 
				mapping.append((p["start"], p["end"], np_start, np_start + 1))
				offset_in_premises = offset_in_premises + 1 # character by character, one by one 

		r_start_rel = sentence.index(rule_str) + len("Rule")
		# add str `Rule`
		mapping.append((step["rule_id"]["start"]-4, step["rule_id"]["start"]-3,
						cur+r_start_rel-4, cur+r_start_rel-3))
		mapping.append((step["rule_id"]["start"]-3, step["rule_id"]["start"]-2,
						cur+r_start_rel-3, cur+r_start_rel-2))
		mapping.append((step["rule_id"]["start"]-2, step["rule_id"]["start"]-1,
						cur+r_start_rel-2, cur+r_start_rel-1))
		mapping.append((step["rule_id"]["start"]-1, step["rule_id"]["start"]-0,
						cur+r_start_rel-1, cur+r_start_rel-0)) 
		# add mapping rule id 
		mapping.append((step["rule_id"]["start"], step["rule_id"]["end"],
						cur + r_start_rel, cur + r_start_rel + len(step["rule_id"]["value"])))

		d_start_rel = sentence.index(derived_str) + 1  # skip the opening backtick
		mapping.append((step["derived"]["start"], step["derived"]["end"],
						cur + d_start_rel, cur + d_start_rel + len(step["derived"]["value"])))

		parts.append(sentence_full)
		cur += len(sentence_full)

	# --- final validate line ---
	if parsed["final"]:
		f = parsed["final"]
		kb_facts = f["kb_snapshot"]["facts"]
		kb_str = ", ".join(ft["letter"] for ft in kb_facts)
		kb_braced = "{" + kb_str + "}"
		sentence = final_template.format(
			kb_snapshot=kb_str,
			kb_snapshot_braced=kb_braced,
			question=f["question"]["value"],
			answer=f["answer"]["value"],
		)
		if kb_facts and kb_str in sentence:
			kb_start_rel = sentence.index(kb_str)
			offset_in_kb = 0
			for ft in kb_facts:
				idx = kb_str.index(ft["letter"], offset_in_kb)
				nf_start = cur + kb_start_rel + idx
				mapping.append((ft["start"], ft["end"], nf_start, nf_start + len(ft["letter"])))
				offset_in_kb = idx + len(ft["letter"])
		q_rel = sentence.index(f["question"]["value"])
		mapping.append((f["question"]["start"], f["question"]["end"],
						cur + q_rel, cur + q_rel + len(f["question"]["value"])))
		a_rel = sentence.rindex(f["answer"]["value"])
		mapping.append((f["answer"]["start"], f["answer"]["end"],
						cur + a_rel, cur + a_rel + len(f["answer"]["value"])))
		sentence_full = sentence + "\n"
		parts.append(sentence_full)
		cur += len(sentence_full)

	return "".join(parts), mapping


# --------------------------------------------------------------------------
# 3. TOP-LEVEL: convert the full prompt (multiple blocks separated by "-------")
# --------------------------------------------------------------------------
def convert_prompt(full_text: str, step_template: str, final_template: str
                    ) -> Tuple[str, List[Tuple[int, int, int, int]]]:
    blocks = full_text.split(SEP)
    new_blocks = []
    mapping: List[Tuple[int, int, int, int]] = []
    old_offset = 0
    new_offset = 0
    for block in blocks:
        parsed = parse_block(block, old_offset)
        new_block_text, block_mapping = render_block(parsed, step_template, final_template, new_offset)
        new_blocks.append(new_block_text)
        mapping.extend(block_mapping)
        old_offset += len(block) + len(SEP)
        new_offset += len(new_block_text) + len(SEP)
    return SEP.join(new_blocks), mapping


# # --------------------------------------------------------------------------
# # 4. REMAP offset (causal_spans / logit_diff_spans)
# # --------------------------------------------------------------------------
# def remap_span(span: List[int], mapping: List[Tuple[int, int, int, int]]) -> Optional[List[int]]:
#     old_start, old_end = span
#     for (os, oe, ns, ne) in mapping:
#         if os <= old_start and old_end <= oe:
#             return [ns + (old_start - os), ns + (old_end - os)]
#     return None  # token not found (e.g., span falls between tokens or punctuation)

# --------------------------------------------------------------------------
# 4. REMAP offset (causal_spans / logit_diff_spans)
# --------------------------------------------------------------------------
def remap_span(span: List[int], mapping: List[Tuple[int, int, int, int]]) -> Optional[List[int]]:
	old_start, old_end = span
	for i_c, (os, oe, ns, ne) in enumerate(mapping):
		if os == old_start:
			for i_c2 in range(i_c, len(mapping)):
				next_mapping_os, next_mapping_oe, next_mapping_ns, _ = mapping[i_c2]
				if old_end == next_mapping_oe:
					return [ns + (old_start - os), next_mapping_ns + (old_end - next_mapping_os)]
				if old_end < next_mapping_oe:
					break 

	return None  # cannot find the corresponding token (e.g., span lies between tokens or punctuation)


def convert_key_token_positions(ktp: Dict, mapping: List[Tuple[int, int, int, int]]) -> Dict:
    new_ktp = copy.deepcopy(ktp)
    new_ktp["causal_spans"] = [remap_span(s, mapping) for s in ktp.get("causal_spans", [])]
    new_ktp["logit_diff_spans"] = [remap_span(s, mapping) for s in ktp.get("logit_diff_spans", [])]
    # first_use_rs_step_idx is invariant: the number of reasoning steps does not change across formats
    return new_ktp


# --------------------------------------------------------------------------
# 5. Wrapper for one dataset item
# --------------------------------------------------------------------------
DEFAULT_STEP_TEMPLATE = "Given proven {premise_word} {premises}, apply {rule}, we get {derived}."
DEFAULT_FINAL_TEMPLATE = "Therefore, the truth value of `{question}` is {answer}."


def convert_dataset_item(item: Dict,
                          step_template: str = DEFAULT_STEP_TEMPLATE,
                          final_template: str = DEFAULT_FINAL_TEMPLATE,
                          spans_source: str = "clean") -> Dict:
    pair = item["clean-corrupt-pair"]
    ktp = item["clean-corrupt-pair"]["key_token_positions"] 

    new_clean, mapping_clean = convert_prompt(pair["clean"], step_template, final_template)
    new_corrupt, mapping_corrupt = convert_prompt(pair["corrupt"], step_template, final_template)

    new_pair = dict(pair)
    new_pair["clean"] = new_clean
    new_pair["corrupt"] = new_corrupt

    mapping = mapping_clean if spans_source == "clean" else mapping_corrupt
    new_ktp = convert_key_token_positions(ktp, mapping)

    new_item = dict(item)
    new_item["clean-corrupt-pair"] = new_pair
    new_item["clean-corrupt-pair"]["key_token_positions"] = new_ktp
    return new_item


def validate_change_format(
		STEP_TMPL = "Currently the known facts are {kb_snapshot_braced}. Given proven {premise_word} {premises} apply {rule}, we get {derived}.",
		FINAL_TMPL = "The final known facts are {kb_snapshot_braced}. Therefore, the truth value of `{question}` is {answer}.",
		path_old_data = './data/D_pair/symbv1/cma_v2/clean_corrupt_prompt_lr_cma_traversal_alg.json',
		sub_folder_out = 'cot_templ',
	):

	
	# sample = {
	# "clean-corrupt-pair": {
	# "id": 0,
	# "clean": "### Given list of facts and rules:\n# (Rule1): If Q, H then A\n# (Rule2): If R then A\n# (Rule3): If A then J\n# (Rule4): If T then J\n# (Rule5): If H, J then C\n# (Rule6): If E, Q then D\n# (Rule7): If J, P then R\n# (Rule8): If O, J then U\n# (Rule9): R is true\n# (Rule10): B is true\n# (Rule11): T is true\n# (Question): truth value of J?\n# (Answer): Start from the object mentioned in the question: J\nKB = {R, B, T}\n=> F(KB['R'], Rule2) => `A`\nKB = {R, B, T, A}\n=> F(KB['T'], Rule4) => `J`\nKB = {R, B, T, A, J}\n=> Validate(KB, Question=`J`) = True.\n-------\n### Given list of facts and rules:\n# (Rule1): If U then V\n# (Rule2): If K, W then L\n# (Rule3): If P, E then O\n# (Rule4): If E then S\n# (Rule5): If I, F then R\n# (Rule6): If S then Q\n# (Rule7): If O then S\n# (Rule8): P is true\n# (Rule9): E is true\n# (Rule10): I is true\n# (Question): truth value of S?\n# (Answer): Start from the object mentioned in the question: S\nKB = {P, E, I}\n=> F(KB['P', 'E'], Rule3) => `O`\nKB = {P, E, I, O}\n=> F(KB['E'], Rule4) => `S`\nKB = {P, E, I, O, S}\n=> Validate(KB, Question=`S`) = True.\n-------\n### Given list of facts and rules:\n# (Rule1): If O then H\n# (Rule2): If T, F then O\n# (Rule3): If L then P\n# (Rule4): If D then A\n# (Rule5): If T then K\n# (Rule6): If B, G then W\n# (Rule7): If T, A then F\n# (Rule8): If N, O then G\n# (Rule9): If E, V then N\n# (Rule10): If P then C\n# (Rule11): If C then W\n# (Rule12): If D, N then U\n# (Rule13): If J, A then M\n# (Rule14): If C, V then G\n# (Rule15): D is true\n# (Rule16): L is true\n# (Rule17): N is true\n# (Rule18): O is true\n# (Rule19): S is true\n# (Rule20): K is true\n# (Question): truth value of H?\n# (Answer): Start from the object mentioned in the question: H\nKB = {D, L, N, O, S, K}\n=> F(KB['D'], Rule4) => `A`\nKB = {D, L, N, O, S, K, A}\n=> F(KB['D', 'N'], Rule12) => `U`\nKB = {D, L, N, O, S, K, A, U}\n=> F(KB['L'], Rule3) => `P`\nKB = {D, L, N, O, S, K, A, U, P}\n=> F(KB['N', 'O'], Rule8) => `G`\nKB = {D, L, N, O, S, K, A, U, P, G}\n=> F(KB['O'], Rule1) => `H`\nKB = {D, L, N, O, S, K, A, U, P, G, H}\n=> Validate(KB, Question=`H`) = True.",
	# "corrupt": "### Given list of facts and rules:\n# (Rule1): If Q, H then A\n# (Rule2): If R then A\n# (Rule3): If A then J\n# (Rule4): If T then J\n# (Rule5): If H, J then C\n# (Rule6): If E, Q then D\n# (Rule7): If J, P then R\n# (Rule8): If O, J then U\n# (Rule9): R is true\n# (Rule10): B is true\n# (Rule11): T is true\n# (Question): truth value of J?\n# (Answer): Start from the object mentioned in the question: J\nKB = {R, B, T}\n=> F(KB['R'], Rule2) => `A`\nKB = {R, B, T, A}\n=> F(KB['A'], Rule3) => `J`\nKB = {R, B, T, A, J}\n=> Validate(KB, Question=`J`) = True.\n-------\n### Given list of facts and rules:\n# (Rule1): If U then V\n# (Rule2): If K, W then L\n# (Rule3): If P, E then O\n# (Rule4): If E then S\n# (Rule5): If I, F then R\n# (Rule6): If S then Q\n# (Rule7): If O then S\n# (Rule8): P is true\n# (Rule9): E is true\n# (Rule10): I is true\n# (Question): truth value of S?\n# (Answer): Start from the object mentioned in the question: S\nKB = {P, E, I}\n=> F(KB['P', 'E'], Rule3) => `O`\nKB = {P, E, I, O}\n=> F(KB['O'], Rule7) => `S`\nKB = {P, E, I, O, S}\n=> Validate(KB, Question=`S`) = True.\n-------\n### Given list of facts and rules:\n# (Rule1): If O then H\n# (Rule2): If T, F then O\n# (Rule3): If L then P\n# (Rule4): If D then A\n# (Rule5): If T then K\n# (Rule6): If B, G then W\n# (Rule7): If T, A then F\n# (Rule8): If N, O then G\n# (Rule9): If E, V then N\n# (Rule10): If P then C\n# (Rule11): If C then W\n# (Rule12): If D, N then U\n# (Rule13): If J, A then M\n# (Rule14): If C, V then G\n# (Rule15): D is true\n# (Rule16): L is true\n# (Rule17): N is true\n# (Rule18): O is true\n# (Rule19): S is true\n# (Rule20): K is true\n# (Question): truth value of H?\n# (Answer): Start from the object mentioned in the question: H\nKB = {D, L, N, O, S, K}\n=> F(KB['D'], Rule4) => `A`\nKB = {D, L, N, O, S, K, A}\n=> F(KB['D', 'N'], Rule12) => `U`\nKB = {D, L, N, O, S, K, A, U}\n=> F(KB['L'], Rule3) => `P`\nKB = {D, L, N, O, S, K, A, U, P}\n=> F(KB['P'], Rule10) => `C`\nKB = {D, L, N, O, S, K, A, U, P, C}\n=> F(KB['C'], Rule11) => `W`\nKB = {D, L, N, O, S, K, A, U, P, C, W}\n=> F(KB['N', 'O'], Rule8) => `G`\nKB = {D, L, N, O, S, K, A, U, P, C, W, G}\n=> F(KB['O'], Rule1) => `H`\nKB = {D, L, N, O, S, K, A, U, P, C, W, G, H}\n=> Validate(KB, Question=`H`) = True.",

	# "key_token_positions": {
	# 	"causal_spans": [[464, 465], [473, 474], [989, 990], [998, 999]],
	# 	"logit_diff_spans": [[1901, 1902]],
	# 	"first_use_rs_step_idx": 3
	# }
	# },
	# }

	prev_data = json.load(open(path_old_data))
	count_e = len(prev_data)
	# fix the problem of empty space in Rule
	if 'clean_corrupt_prompt_lr_cma_previous_tok_rule_selection.json' in path_old_data or \
		'clean_corrupt_prompt_lr_cma_previous_tok_rs_caused_by_ps.json'in path_old_data :
		for i_e in range(count_e):
			start_causal, end_causal = prev_data[i_e]["clean-corrupt-pair"]["key_token_positions"] ["causal_spans"][0]
			if prev_data[i_e]["clean-corrupt-pair"]["clean"][start_causal :  end_causal] == ' Rule':
				prev_data[i_e]["clean-corrupt-pair"]["key_token_positions"] ["causal_spans"][0] = [start_causal+1, end_causal]


	# checking_idx = 10 %len(prev_data)
	# checking_idx = 2 %len(prev_data)
	clean_sample_idx = []
	new_data_format = []
	for checking_idx  in range(len(prev_data)):
		sample = prev_data[checking_idx]

		# ---- 1. Check whether the original span points to the correct location in the clean text ----
		clean_old = sample["clean-corrupt-pair"]["clean"]
		print("=== Original span content (in clean text) ===")
		for s in sample["clean-corrupt-pair"]["key_token_positions"] ["causal_spans"]:
			print(s, "->", repr(clean_old[s[0]:s[1]]))
		for s in sample["clean-corrupt-pair"]["key_token_positions"] ["logit_diff_spans"]:
			print(s, "->", repr(clean_old[s[0]:s[1]]))

		# ---- 2. Convert ----
		new_item = convert_dataset_item(sample, step_template=STEP_TMPL, final_template=FINAL_TMPL)
		if None in new_item["clean-corrupt-pair"]["key_token_positions"] ["causal_spans"]:
			print("ffff")

		new_item["clean-corrupt-pair"]['old_index'] = checking_idx

		clean_new = new_item["clean-corrupt-pair"]["clean"]
		corrupt_new = new_item["clean-corrupt-pair"]["corrupt"]

		print("\n=== CLEAN sau khi convert ===")
		# print(clean_new)

		print("\n=== New spans after remap (must point to the same content) ===")
		for old_s, new_s in zip(sample["clean-corrupt-pair"]["key_token_positions"] ["causal_spans"],
								new_item["clean-corrupt-pair"]["key_token_positions"] ["causal_spans"]):
			content_old = clean_old[old_s[0]:old_s[1]]
			content_new = clean_new[new_s[0]:new_s[1]] if new_s else None
			ok = "OK" if content_new == content_old else "MISMATCH"
			print(f"{old_s} -> {new_s} | old={content_old!r} new={content_new!r} [{ok}]")
			if ok == 'MISMATCH':
				break 

		if ok == 'MISMATCH':
			continue 

		for old_s, new_s in zip(sample["clean-corrupt-pair"]["key_token_positions"] ["logit_diff_spans"],
								new_item["clean-corrupt-pair"]["key_token_positions"] ["logit_diff_spans"]):
			content_old = clean_old[old_s[0]:old_s[1]]
			content_new = clean_new[new_s[0]:new_s[1]] if new_s else None
			ok = "OK" if content_new == content_old else "MISMATCH"
			print(f"{old_s} -> {new_s} | old={content_old!r} new={content_new!r} [{ok}]")
			if ok == 'MISMATCH':
				break 

		if ok == 'MISMATCH':
			continue 

		clean_sample_idx.append(checking_idx)
		new_data_format.append(new_item)

	print("count err:", len(prev_data) - len(clean_sample_idx))
	print(clean_sample_idx)

	path_old_data_folder = "/".join(path_old_data.split("/")[:-1])
	file_name =  path_old_data.split("/")[-1]
	os.makedirs(path_old_data_folder+f"/{sub_folder_out}/", exist_ok=True)
	json.dump(new_data_format, open(f"{path_old_data_folder}/{sub_folder_out}/{file_name}", 'wt'), indent=1)
	return len(prev_data) - len(clean_sample_idx)


if __name__ == "__main__":
	random.seed(50)

	data_out_folder = "./data/D_pair_eval/symbv1/"
	if '/D_pair_eval/' in data_out_folder:
		random.seed(55)
	if '/D_pair_final2/' in data_out_folder:
		random.seed(60)
	if '/D_pair_final3/' in data_out_folder:
		random.seed(60)

	os.makedirs(data_out_folder, exist_ok=True)
	
	# # =========================
	for corrupt_type in ['traversal_alg','premise_selection_termination', 'premise_selection', 'rule_selection', 'rs_caused_by_ps'][:1]:
		COUNT_TRIAL = 50 
		if corrupt_type == 'traversal_alg':
			INSTRUCTION_PROMPT="### Given a list of facts and rules, solve the following logical reasoning problem using a traversal algorithm (e.g., BFS or DFS), following the few-shot demonstrations."
			COUNT_TRIAL = 500

		generate_cc_pair_for_cma(corrupt_type=corrupt_type, output_folder=data_out_folder, COUNT_TRIAL=COUNT_TRIAL)
		generate_cc_pair_for_cma_at_previous_tok(corrupt_type=corrupt_type, output_folder=data_out_folder)
	
	count_err = 0
	for corrupt_type in [ 'traversal_alg', 'premise_selection_termination', 'premise_selection', 'rule_selection', 'rs_caused_by_ps'][:1]:
		for file_name in glob.glob(f'{data_out_folder}/*_{corrupt_type}.json'):
			print(file_name) 			
			
			# validate_change_format(
			# 	STEP_TMPL = "Derived_premises = {kb_snapshot_braced}.\nApply ({premises} {rule}) => {derived}.",
			# 	FINAL_TMPL = "Derived_premises = {kb_snapshot_braced}.\nAnswer (Question=`{question}`) = {answer}.",
			# 	path_old_data = file_name,
			# 	sub_folder_out='/../symbv2')
			
			# validate_change_format(
			# 	STEP_TMPL = "KB snapshot: {kb_snapshot_braced}.\nInfer ({premises} {rule}) -> {derived}.",
			# 	FINAL_TMPL = "KB snapshot: {kb_snapshot_braced}.\nCheck (Question=`{question}`) -> {answer}.",
			# 	path_old_data = file_name,
			# 	sub_folder_out='/../symbv3')

			validate_change_format(
				STEP_TMPL = "Currently the known facts are {kb_snapshot_braced}. Given proven {premise_word} {premises} apply {rule}, we get {derived}.",
				FINAL_TMPL = "The final known facts are {kb_snapshot_braced}. Therefore, the truth value of `{question}` is {answer}.",
				path_old_data = file_name,
				sub_folder_out='/../cotv1')
			
			# count_err += validate_change_format(
			# 	STEP_TMPL = "The knowledge base currently contains {kb_snapshot_braced}. Since {premise_word} {premises} have been established, applying {rule} infers {derived}.",
			# 	FINAL_TMPL = "From the completed knowledge base {kb_snapshot_braced}, we infer that {question} has truth value {answer}.",
			# 	path_old_data = file_name,
			# 	sub_folder_out='/../cotv2') 
		print(corrupt_type, "count_err=", count_err)
		
	print(count_err)