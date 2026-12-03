from utils_transformer import count_tokens
import utils

RAG_PROMPT = """
'''
{rag_codes}
'''
{code}
"""


def build_rag_prompt_fill(sample, num_rags, tokenizer, max_length):
    rag_slices = sample.get("rags")
    assert len(rag_slices) >= num_rags

    all_rag_slices = rag_slices[::-1]
    selected_slices = all_rag_slices[:num_rags]

    prompt_input_ids = sample.get("prompt_input_ids")
    current_file = sample["metadata"]["file"]

    valid_slices = [s for s in selected_slices if len(s["input_ids"]) > 0]

    if not valid_slices:
        return tokenizer.decode(prompt_input_ids)

    if len(selected_slices) == 1 and len(selected_slices[0]["input_ids"]) == 0:
        return tokenizer.decode(prompt_input_ids)

    def build_prompt_from_slices(rag_slices_list):
        rag_codes = ""
        for s in rag_slices_list:
            slice_file = s["metadata"].get("file", current_file)
            slice_code = tokenizer.decode(s["input_ids"])
            rag_codes += f"# {slice_file}\n{slice_code}\n\n"

        current_code = f"# {current_file}\n{tokenizer.decode(prompt_input_ids)}"
        rag_prompt = RAG_PROMPT.format(rag_codes=rag_codes.strip(), code=current_code).strip()
        return rag_prompt

    rag_prompt = build_prompt_from_slices(valid_slices)
    current_token_count = count_tokens(tokenizer, rag_prompt)
    used_slices_count = len(valid_slices)

    while current_token_count < max_length and used_slices_count < len(all_rag_slices):
        next_slice = all_rag_slices[used_slices_count]

        if len(next_slice["input_ids"]) == 0:
            used_slices_count += 1
            continue

        new_slices = valid_slices + [next_slice]
        new_prompt = build_prompt_from_slices(new_slices)
        new_token_count = count_tokens(tokenizer, new_prompt)

        if new_token_count <= max_length:
            valid_slices.append(next_slice)
            rag_prompt = new_prompt
            current_token_count = new_token_count
            used_slices_count += 1
        else:
            break

    while count_tokens(tokenizer, rag_prompt) > max_length and len(valid_slices) > 0:
        valid_slices = valid_slices[1:]
        if valid_slices:
            rag_prompt = build_prompt_from_slices(valid_slices)
        else:
            return tokenizer.decode(prompt_input_ids)

    return rag_prompt


def build_rag_prompt(sample, num_rags, tokenizer, max_length):
    rag_slices = sample.get("rags")

    prompt_input_ids = sample.get("prompt_input_ids")
    prompt_code = tokenizer.decode(prompt_input_ids)
    if len(rag_slices) == 1 and len(rag_slices[0]["input_ids"]) == 0:
        return prompt_code

    for i in range(num_rags, 0, -1):
        current_file = sample["metadata"]["file"]
        current_slices = rag_slices[:i][::-1]
        rag_codes = ""
        for s in current_slices:
            slice_file = s["metadata"].get("file", current_file)
            slice_code = tokenizer.decode(s["input_ids"])
            rag_codes += f"# {slice_file}\n{slice_code}\n\n"

        current_code = f"# {current_file}\n{prompt_code}"
        current_prompt = RAG_PROMPT.format(rag_codes=rag_codes.strip(), code=current_code).strip()

        if count_tokens(tokenizer, current_prompt) > max_length:
            rag_prompt = current_prompt
        else:
            break

    # while count_tokens(tokenizer, rag_prompt) > max_length:
    #     rag_prompt = "\n".join(rag_prompt.split("\n")[1:])
    rag_prompt = current_prompt

    return rag_prompt


def build_rag_prompt_by_data(data, num_rags, tokenizer, max_length):
    # length = []
    for sample in utils.tqdm(data):
        prompt = build_rag_prompt(sample, num_rags, tokenizer, max_length)
        # prompt = build_rag_prompt_fill(sample, num_rags, tokenizer, max_length)
        sample.update({"rag_prompt": prompt})
        # length.append(count_tokens(tokenizer, prompt))
        # print(prompt)
        # exit()

    # print(sorted(length))
    # exit()

    return data


def build_fim_prompt(prefix, suffix, file, tokenizer, chunk_size):
    file_sep = tokenizer.file_sep_token
    prefix_token = tokenizer.fim_prefix_token
    suffix_token = tokenizer.fim_suffix_token
    middle_token = tokenizer.fim_middle_token
    tokenizer.truncation_side = "left"
    prefix_input_ids = tokenizer(prefix, truncation=True, max_length=chunk_size)["input_ids"]
    tokenizer.truncation_side = "right"
    suffix_input_ids = tokenizer(suffix, truncation=True, max_length=chunk_size)["input_ids"]
    tokenizer.truncation_side = "left"  # reset
    prefix = tokenizer.decode(prefix_input_ids)
    suffix = tokenizer.decode(suffix_input_ids)

    return f"{file_sep}{file}{prefix_token}{prefix}{suffix_token}{suffix}{middle_token}"
