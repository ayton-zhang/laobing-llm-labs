#%% Load dependencies
import os
import torch
os.environ["HF_HOME"] = r"D:\laobing_LLM\course_2\hf_cache"
from datasets import load_dataset
import evaluate
from transformers import AutoModelForCausalLM, AutoTokenizer


#%% Check the dataset
dataset = load_dataset(path="knkarthick/dialogsum")
print(dataset)


# %%Load the model and check the memory
model = AutoModelForCausalLM.from_pretrained(r"D:\laobing_LLM\course_2\models\Qwen2.5-0.5B-Instruct", trust_remote_code=True, use_kernels=False).to("cuda")
tokenizer = AutoTokenizer.from_pretrained(r"D:\laobing_LLM\course_2\models\Qwen2.5-0.5B-Instruct", trust_remote_code=True)
memory = torch.cuda.memory_allocated() / 1024 ** 3 # the default config is bfloat16


# %% Compare total params with trainable params
total_params = 0
trainable_params = 0
for param in model.parameters():
    total_params += param.numel()
    if param.requires_grad:
        trainable_params += param.numel()
print(f"Total params are {total_params}, trainable params are {trainable_params} which is {100*trainable_params/total_params}% of total params")


# %%Zero shot answer(inference)
dialogue = dataset["test"][200]["dialogue"]
summary = dataset["test"][200]["summary"]
prompt = f"Please summarize the following dialogue:\n\n{dialogue}\n\nSummary:\n\n"
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False,
                                     add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=512, do_sample=False)
input_len = inputs["input_ids"].shape[1]

print(text)
print("---------------------")
print(tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True))
print("---------------------")
print(summary)


# %%Preprocess dataset for training
def tokenize_function(examples):
    start_prompt = "Please summarize the following dialogue:\n\n"
    end_prompt = "\n\nSummary:\n\n"
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": start_prompt + examples["dialogue"] + end_prompt}], tokenize=False, add_generation_prompt=True)
    summary = examples["summary"]
    prompt_ids = tokenizer(prompt)["input_ids"]
    summary_ids = tokenizer(summary)["input_ids"]
    examples["input_ids"] = prompt_ids + summary_ids + [tokenizer.eos_token_id]
    examples["labels"] = [-100] * len(prompt_ids) + summary_ids + [tokenizer.eos_token_id]
    examples["attention_mask"] = [1] * len(examples["input_ids"])

    return examples

tokenized_dataset = dataset.map(tokenize_function, batched=False)
tokenized_dataset = tokenized_dataset.remove_columns(["id", "dialogue", "summary", "topic"])
print(tokenized_dataset)


# %% Full parameter finetuning
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
output_dir = r"D:\laobing_LLM\course_2\outputs\full_ft_05b"
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True)
training_args = TrainingArguments(
    output_dir,
    learning_rate=1e-5,
    num_train_epochs=1,
    weight_decay=0.01,
    logging_steps=1,
    per_device_train_batch_size=1,   # 单步只算 1 条样本，大幅压低前向激活值和 logits 显存
    gradient_checkpointing=True,     # 梯度检查点：不存全部中间激活值、反向时重算，用少量时间换大幅省显存
    gradient_accumulation_steps=8,   # 累积 8 步梯度再更新 1 次权重，显存按 batch=1 算，更新效果等价于 batch=8
    bf16=True                        # 开启 BF16 混合精度训练，省显存且 3060 原生支持
)
model.config.use_cache = False       # 训练不用 KV Cache，关闭可省显存且避免与 gradient_checkpointing 冲突
trainer = Trainer(
    model,
    training_args,
    data_collator,
    tokenized_dataset["train"].select(range(1000)),
    tokenized_dataset["validation"].select(range(100))
)
trainer.train()
# TrainOutput(
# global_step=125, 
# training_loss=1.27944287109375, 


# %% save model
print(torch.cuda.max_memory_allocated() / 1024**3)
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)


# %% human evaluation
og_model = AutoModelForCausalLM.from_pretrained(r"D:\laobing_LLM\course_2\models\Qwen2.5-0.5B-Instruct", use_kernels=False).to("cuda")
og_model.eval()
ft_model = AutoModelForCausalLM.from_pretrained(output_dir, use_kernels=False).to("cuda")
ft_model.config.use_cache = True# 使用kv_cache来做推理
ft_model.eval()
og_outputs = og_model.generate(**inputs, max_new_tokens=512, do_sample=False)
ft_outputs = ft_model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(text)
print("---------------------")
print(f"original answer:\n\n{tokenizer.decode(og_outputs[0][input_len:], skip_special_tokens=True)}")
print("---------------------")
print(f"finetuned answer:\n\n{tokenizer.decode(ft_outputs[0][input_len:], skip_special_tokens=True)}")
print("---------------------")
print(f"human reference:\n\n{summary}")


# %%Rouge evaluation for full finetuning
def generate_summary(evaluate_model, dialogue):
    prompt = f"Please summarize the following dialogue:\n\n{dialogue}\n\nSummary:\n\n"
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, 
                                         tokenize=False,
                                         add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = evaluate_model.generate(**inputs, max_new_tokens=512, do_sample=False)
    input_len = inputs["input_ids"].shape[1]
    return tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
dialogues = dataset["test"][0:20]["dialogue"]
human_summaries = dataset["test"][0:20]["summary"]
og_summaries = []
ft_summaries = []
for dialogue in dialogues:
    og = generate_summary(og_model, dialogue)
    ft = generate_summary(ft_model, dialogue)
    og_summaries.append(og)
    ft_summaries.append(ft)

rouge = evaluate.load("rouge")
og_results = rouge.compute(predictions=og_summaries, references=human_summaries, use_aggregator=True, use_stemmer=True)
ft_results = rouge.compute(predictions=ft_summaries, references=human_summaries, use_aggregator=True, use_stemmer=True)
for k in og_results.keys():
    print((ft_results[k]-og_results[k])*100)
# {'rouge1': np.float64(0.21487270057358113),
#  'rouge2': np.float64(0.05053529504669062),
#  'rougeL': np.float64(0.1545569770214013),
#  'rougeLsum': np.float64(0.15493218650334284)}

# {'rouge1': np.float64(0.4011736369544006),
#  'rouge2': np.float64(0.11210426371757254),
#  'rougeL': np.float64(0.2780310824873725),
#  'rougeLsum': np.float64(0.27902096242928054)}

# 18.63009363808195
# 6.156896867088192
# 12.347410546597121
# 12.40887759259377


# %% peft lora16 setup
base_model = AutoModelForCausalLM.from_pretrained(r"D:\laobing_LLM\course_2\models\Qwen2.5-0.5B-Instruct", use_kernels=False).to("cuda")
base_model.config.use_cache = False
# 清理显存统计
torch.cuda.reset_peak_memory_stats()
from peft import LoraConfig, get_peft_model, TaskType
print(base_model.parameters)
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)
peft_model = get_peft_model(base_model, lora_config)
peft_model.print_trainable_parameters()
# trainable params: 1,081,344 || all params: 495,114,112 || trainable%: 0.2184


# %% train the adapter
peft_output_dir = r"D:\laobing_LLM\course_2\outputs\lora16_05b_r16"
training_args = TrainingArguments(
    peft_output_dir,
    learning_rate=2e-4, # 要训练的参数量较少，可以学的快一点
    num_train_epochs=1,
    weight_decay=0.01,
    logging_steps=1,
    per_device_train_batch_size=1,   
    gradient_checkpointing=False,     
    gradient_accumulation_steps=8,   
    bf16=True                        
)
peft_trainer = Trainer(
    peft_model,
    training_args,
    data_collator,
    tokenized_dataset["train"].select(range(1000)),
    tokenized_dataset["validation"].select(range(100))
)
peft_trainer.train()
peft_trainer.save_model(peft_output_dir)


# %% load adapater
from peft import PeftModel
peft_model_base = AutoModelForCausalLM.from_pretrained(r"D:\laobing_LLM\course_2\models\Qwen2.5-0.5B-Instruct", use_kernels=False).to("cuda")
peft_eval_model = PeftModel.from_pretrained(peft_model_base, peft_output_dir, is_trainable=False)
peft_eval_model.print_trainable_parameters()
peft_eval_model.config.use_cache = True
peft_eval_model.eval()

# %% eval lora16
lora16_summaries = []
for dialogue in dialogues:
    lora16 = generate_summary(peft_eval_model, dialogue)
    lora16_summaries.append(lora16)
    # og = generate_summary(og_model, dialogue)
    # ft = generate_summary(ft_model, dialogue)
    # og_summaries.append(og)
    # ft_summaries.append(ft)

rouge = evaluate.load("rouge")
lora16_results = rouge.compute(predictions=lora16_summaries, references=human_summaries, use_aggregator=True, use_stemmer=True)
# og_results = rouge.compute(predictions=og_summaries, references=human_summaries, use_aggregator=True, use_stemmer=True)
# ft_results = rouge.compute(predictions=ft_summaries, references=human_summaries, use_aggregator=True, use_stemmer=True)
# %% show comparisons
for k in og_results.keys():
    print(f"{k}: lora16 - original {(lora16_results[k]-og_results[k])*100}")
    print(f"{k}: lora16 - full {(lora16_results[k]-ft_results[k])*100}")
    print("------------------------------------")
# rouge1: lora16 - original 16.3912332378441
# rouge1: lora16 - full -2.2388604002378463
# ------------------------------------
# rouge2: lora16 - original 3.997235861382252
# rouge2: lora16 - full -2.15966100570594
# ------------------------------------
# rougeL: lora16 - original 10.695233777505415
# rougeL: lora16 - full -1.6521767690917066
# ------------------------------------
# rougeLsum: lora16 - original 10.65864548358052
# rougeLsum: lora16 - full -1.75023210901325
# ------------------------------------

# %% lora experiment lora8, qlora
import gc
from transformers import BitsAndBytesConfig
from peft import prepare_model_for_kbit_training

def run_lora_experiment(mode, r, lora_alpha, target_modules):
    gc.collect()                          # 触发 Python 垃圾回收，清理上一轮实验残留对象
    torch.cuda.empty_cache()              # 归还 PyTorch 缓存池中未使用的显存
    torch.cuda.reset_peak_memory_stats()  # 重置峰值显存统计，确保只记录本轮
    model_path = r"D:\laobing_LLM\course_2\models\Qwen2.5-0.5B-Instruct"

    if mode == "lora16":
        base_model = AutoModelForCausalLM.from_pretrained(model_path, use_kernels=False).to("cuda")
    elif mode == "lora8":
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        # device_map={"":0}：加载量化权重时直接映射到 GPU 0（量化模型不能在加载后再 .to("cuda")）
        base_model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=quantization_config, use_kernels=False, device_map={"": 0})
        base_model = prepare_model_for_kbit_training(base_model)
    elif mode == "qlora":
        quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        base_model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=quantization_config, use_kernels=False, device_map={"": 0})
        base_model = prepare_model_for_kbit_training(base_model)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    base_model.config.use_cache = False   # 训练不用 KV Cache

    # 挂载 LoRA（和前面 peft lora16 setup 一样）
    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    peft_model = get_peft_model(base_model, lora_config)
    peft_model.print_trainable_parameters()

    # 训练（和前面 train the adapter 一样，统一开 gradient_checkpointing 方便公平对比显存）
    peft_output_dir = rf"D:\laobing_LLM\course_2\outputs\{mode}_r{r}_m{len(target_modules)}"
    training_args = TrainingArguments(
        peft_output_dir,
        learning_rate=2e-4,
        num_train_epochs=1,
        weight_decay=0.01,
        logging_steps=25,
        per_device_train_batch_size=1,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},  # 避免 LoRA + gradient_checkpointing 梯度报错
        gradient_accumulation_steps=8,
        bf16=True
    )
    peft_trainer = Trainer(
        peft_model,
        training_args,
        data_collator,
        tokenized_dataset["train"].select(range(1000)),
        tokenized_dataset["validation"].select(range(100))
    )
    train_output = peft_trainer.train()
    peak_vram = torch.cuda.max_memory_allocated() / 1024**3
    peft_trainer.save_model(peft_output_dir)

 
    peft_model.gradient_checkpointing_disable()
    peft_model.config.use_cache = True
    peft_model.eval()
    summaries = []
    for dialogue in dialogues:
        summaries.append(generate_summary(peft_model, dialogue))
    results = rouge.compute(predictions=summaries, references=human_summaries, use_aggregator=True, use_stemmer=True)

    # 清理显存，避免影响下一轮
    del peft_trainer, peft_model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "mode": mode,
        "r": r,
        "target_modules": target_modules,
        "peak_vram_gb": round(peak_vram, 2),
        "train_loss": round(train_output.training_loss, 4),
        "rouge1": round(results["rouge1"] * 100, 2),
        "rouge2": round(results["rouge2"] * 100, 2),
        "rougeL": round(results["rougeL"] * 100, 2),
    }


# %% run comparison experiments
experiments = [
    # 1. 量化对比：LoRA-16 vs LoRA-8 vs QLoRA
    ("lora16", 16, 32, ["q_proj", "v_proj"]),
    ("lora8",  16, 32, ["q_proj", "v_proj"]),
    ("qlora",  16, 32, ["q_proj", "v_proj"]),
    # 2. 超参对比：调 r（8 / 16 / 32 / 64，验证 r 过大收益饱和）和 target_modules（q/v vs q/k/v/o）
    ("lora16",  8,  16, ["q_proj", "v_proj"]),
    ("lora16", 32,  64, ["q_proj", "v_proj"]),
    ("lora16", 64, 128, ["q_proj", "v_proj"]),
    ("lora16", 16,  32, ["q_proj", "k_proj", "v_proj", "o_proj"]),
]

all_results = []
for mode, r, lora_alpha, target_modules in experiments:
    res = run_lora_experiment(mode, r, lora_alpha, target_modules)
    all_results.append(res)
    print(res)
