# %% 加载dependencies
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from openai import OpenAI
from datasets import load_dataset


# %% 加载数据集并查看数据集构成
dataset = load_dataset("knkarthick/dialogsum")
print(dataset)#'id 'dialogue', 'summary', 'topic'


# %% 加载模型
model_dir = "/home/yuteng/.cache/modelscope/models/Qwen--Qwen3.5-0.8B/snapshots/master"
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.bfloat16).to("cuda")


# %% Summary without prompt
indices = [0, 10]
for i, index in enumerate(indices):
    prompt = dataset['train'][index]['dialogue']
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    output = model.generate(**inputs, max_new_tokens=256)
    input_len = inputs.input_ids.shape[1]
    print(f"Example {i + 1}:")
    print(f"input dialogue {index}:", prompt)
    print("--------------------------------------------------")
    print(f"summary without prompt {index}:", tokenizer.decode(output[0][input_len:], skip_special_tokens=True))
    print("--------------------------------------------------")
    print(f"human summary {index}:", dataset['train'][index]['summary'])


# %% summary模板，关闭thinking，加入assistant角色
def summary_template(prompt, enable_thinking=False, generation_config=None):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages,
                                  enable_thinking=enable_thinking,
                                  tokenize=False,
                                  add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=256, generation_config=generation_config)
    input_len = inputs.input_ids.shape[1]
    return tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)



#%% zero-shot prompt模板
prompt_template = {
    "zero shot with instruction": (
        "Summarize the following conversation.\n\n "
        "{dialogue}\n\n"
        "Summary:"
    ),
    "t5 style": (
        "Summarize the following conversation.\n\n"
        "{dialogue}\n\n"
        "What's going on?"
    ),
    "without summary": (
        "Summarize the following conversation.\n\n"
        "{dialogue}\n\n"
    ),
    "rephrase_style":(
        "Write a concise summary of the following dialogue in 1-2 sentences using third-person perspective.\n\n"
        "{dialogue}"
    )
}

for i, index in enumerate(indices):
    dialogue = dataset['train'][index]['dialogue']
    h_summary = dataset['train'][index]['summary']
    print(f"Example {i + 1}:")
    print(f"input dialogue {index}:", dialogue)
    print("--------------------------------------------------")
    for name, template in prompt_template.items():
        prompt = template.format(dialogue=dialogue)
        summary = summary_template(prompt, enable_thinking=False)
        print(f"{name} {index}:", summary)
    print("--------------------------------------------------")
    print(f"human summary {index}:", h_summary)


# %% One Shot & few shot prompt
def oneorfew_shot(num_shots, dialogue_index):
    prompt = ""
    for index in range(num_shots):
        dialogue = dataset['train'][index]['dialogue']
        h_summary = dataset['train'][index]['summary']
        prompt += f"""
Dialogue:
{dialogue}
Summary:
{h_summary}
"""
    if dialogue_index not in range(num_shots):
        dialogue = dataset['train'][dialogue_index]['dialogue']
        prompt += f"""Dialogue:
{dialogue}
Summary:
"""
    else:
        print("dialogue_index should not be in example_indices")
    return prompt

def zero_shot(dialogue_index):
    dialogue = dataset['train'][dialogue_index]['dialogue']
    prompt = f"""Summarize the following conversation.
{dialogue}
Summary:"""
    return prompt
oneshot = summary_template(oneorfew_shot(1, 10))
twoshot = summary_template(oneorfew_shot(2, 10))
threeshot = summary_template(oneorfew_shot(3, 10))
fourshot = summary_template(oneorfew_shot(4, 10))
fiveshot = summary_template(oneorfew_shot(5, 10))
zeroshot = summary_template(zero_shot(10))

print("dialogue:", dataset['train'][10]['dialogue'])
print("--------------------------------------------------")
print("oneshot:", oneshot)
print("twoshot:", twoshot)
print("threeshot:", threeshot)
print("fourshot:", fourshot)
print("fiveshot:", fiveshot)
print("zeroshot:", zeroshot)
# human summary
print("human summary:", dataset['train'][10]['summary'])
# dialogue: 
# #Person1#: Could you do me a favor?
# #Person2#: Sure. What is it?
# #Person1#: Could you run over to the store? We need a few things.
# #Person2#: All right. What do you want me to get?
# #Person1#: Well, could you pick up some sugar?
# #Person2#: Okay. How much?
# #Person1#: A small bag. I guess we also need a few oranges.
# #Person2#: How many?
# #Person1#: Oh, let's see. . . About six.
# #Person2#: Anything else?
# #Person1#: Yes. We're out of milk.
# #Person2#: Okay. How much do you want me to get? A gallon?
# #Person1#: No. I think a half gallon will be enough.
# #Person2#: Is that all?
# #Person1#: I think so. Have you got all that?
# #Person2#: Yes. That's small bag of sugar, four oranges, and a half gallon of milk.
# #Person1#: Do you have enough money?
# #Person2#: I think so.
# #Person1#: Thanks very much. I appreciate it.
# --------------------------------------------------
# oneshot: Mr. Smith is being asked to pick up some sugar, oranges, and milk for a grocery run. He confirms he has the money, and the doctor thanks him for the service.
# smith是谁，doctor是谁，dialogue里没有提到他们的名字，应该是Person1和Person2。
# twoshot: Mrs. Parker picks up the items from the store, pays for the sugar, oranges, and milk, and confirms she has enough money to complete the purchase.
# parker是谁，dialogue里没有提到她的名字，应该是Person2。并且twoshot的总结和dialogue不一致，dialogue里没有提到parker去商店买东西，也没有提到她付钱，只是说她帮忙买东西。
# threeshot: Mrs. Parker is helping Mr. Smith pick up sugar, oranges, and milk for him.
# parker是谁，smith是谁，dialogue里没有提到他们的名字，应该是Person1和Person2。并且threeshot的总结和dialogue不一致，dialogue里没有提到parker帮smith买东西，只是说她帮忙买东西。
# fourshot: The two individuals are discussing a shopping trip. Person 1 asks Person 2 to pick up some sugar, oranges, and milk. Person 2 agrees to help Person 1 with their purchases.
# 这一版终于摆脱了前面 Mr. Smith / Mrs. Parker 的名字幻觉，人物指代（Person 1 / Person 2）和核心事件都准确，风格也最简洁、最接近 human summary；不足之处是细节偏少（没写出具体数量），而且把“请人跑腿买东西”说成了“discussing a shopping trip”，略微有点偏差。
# fiveshot: The exchange concludes with a simple transaction: Person 1 asks for a half-gallon of milk, and Person 2 confirms they have the necessary items (a small bag of sugar, four oranges, and a half-gallon of milk) and are ready to proceed.
# 这不是现场“交易（transaction）”，也不是 Person 2 已经拿到货准备走，而是 Person 1 拜托对方去店里买；Person 1 要买的是糖、橘子、牛奶三样，不只是牛奶；橘子数量被对话末尾 Person2 的口误带偏，写成了 four oranges（Person1 原本要的是 about six）
# zeroshot: Person1 asks Person2 to pick up a small bag of sugar, four oranges, and a half gallon of milk. Person2 confirms the items and asks for the total amount of money. Person1 thanks Person2 and asks if they have enough money.
# 两处细节错误：橘子数量同样被 Person2 的口误带偏成了 four oranges（原文 Person1 要的是 six）;Person2 并没有问总金额，只有 Person1 问对方带的钱够不够。

# human summary: #Person1# asks #Person2# to do a favor. #Person2# agrees and helps buy a small bag of sugar, six oranges, and a half-gallon of milk

#%% GenerationConfig

from transformers import GenerationConfig

test_prompt = oneorfew_shot(4, 10)

configs = {
    "Greedy": GenerationConfig(
        do_sample=False,
    ),
    "0.1 temperature": GenerationConfig(
        do_sample=True,
        temperature=0.1,
    ),
    "2 temperature": GenerationConfig(
        do_sample=True,
        temperature=2.0,
    ),
    "top_k5,top_p0.9": GenerationConfig(
        do_sample=True,
        top_k=5,
        top_p=0.9,
    )
}

for name, config in configs.items():
    print(f"Example {name}:")
    for run in range(2):
        summary = summary_template(test_prompt, generation_config=config)
        print(f"Run {run + 1}: {summary}") 

# Example Greedy:
# Run 1: The two individuals are discussing a shopping trip. Person 1 asks Person 2 to pick up some sugar, oranges, and milk. Person 2 agrees to help Person 1 with their purchases.

# Run 2: The two individuals are discussing a shopping trip. Person 1 asks Person 2 to pick up some sugar, oranges, and milk. Person 2 agrees to help Person 1 with their purchases.
#Greedy模式下，summary每次生成的结果都是一样的.且和前面结果一致，说明默认的设置就是greedy
# Example 0.1 temperature:
# Run 1: Mrs. Parker is asking for help to pick up sugar, oranges, and milk from the store.

# Run 2: The exchange concludes with a simple transaction: Mr. Smith pays for the sugar, oranges, and milk, and the shopkeeper confirms the full amount.
# 尽管只是0.1，但是两次回答不一样，且犯的错误也不一样，人名错的不太一样
# Example 2 temperature:
# Run 1: Because the person asks to obtain milk using money already available, Mr. Doe receives just sugar along with his two items but denies needing any money in his purse. Now who does not see anything in front Mr. Doo.

# Run 2: She has already been the same:

# Dr. Peters offers her to take the money in the name of "Miss Smith?"
# "Well done Dr. Peterson," he asks softly from the corner of another department
# "He is my mother-in-law," Mrs Parker replies, taking the money anyway" from "Miss Smith"" but then smiles faintly at Mrs. Parker,
# "as if we had any shared concern."" and takes the same, repeating the answer
# in all different tones.
# 基本上在胡扯了，和原对话基本上毫不相关
# Example top_k5,top_p0.9:
# Run 1: Dr. Smith's getting a check-up, and Doctor Hawkins advises him to have one every year. Hawkins'll give some information about their classes and medications to help Mr. Smith quit smoking.

# Run 2: Here is the summary of the dialogue:

# Dr. Peters and Mrs. Parker visit Mr. Smith to check on him and provide medical and household assistance. Dr. Peters checks Ricky's vaccination records and administers the necessary vaccines, while Mrs. Parker helps locate the missing keys. Additionally, Mrs. Parker picks up sugar, four oranges, and a half gallon of milk from the store to supply Mr. Smith.
# 这两个怎么会混入第一段对话的内容呢？
#%% top_k和top_p的执行顺序
from transformers import TopKLogitsWarper, TopPLogitsWarper
messages = [{"role": "user", "content": oneorfew_shot(4, 10)}]
text = tokenizer.apply_chat_template(messages, enable_thinking=False, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to("cuda")

#生成第一个词的原始打分
with torch.no_grad():
    logits = model(**inputs).logits[:, -1, :]

#拿到模型最原始的top10候选词概率
probs = torch.softmax(logits, dim=-1)[0]
top10_probs, top10_ids = torch.topk(probs, 10)
print("===模型的top10===")
for rank, (prob, id) in enumerate(zip(top10_probs, top10_ids), 1):
    print(f"第{rank}名：{repr(tokenizer.decode([id]))}概率为{prob.item():.4f}")
# ===模型的top10===
# 第1名：'The'概率为0.1406
# 第2名：'#'概率为0.1245
# 第3名：'Here'概率为0.1099
# 第4名：'Mrs'概率为0.0967
# 第5名：'Dr'概率为0.0854
# 第6名：'Mr'概率为0.0757
# 第7名：'A'概率为0.0277
# 第8名：'This'概率为0.0216
# 第9名：'**'概率为0.0149
# 第10名：'In'概率为0.0149

def show_kept(name, warped_logits):
    kept_ids = torch.where(torch.isfinite(warped_logits[0]))[0]
    kept_ids = kept_ids[warped_logits[0][kept_ids].argsort(descending=True)]
    words = [repr(tokenizer.decode([tid])) for tid in kept_ids]
    print(f"{name} -> 存活 {len(kept_ids)} 个词: {words}")

# 1. 先 K 后 P
k_step1 = TopKLogitsWarper(5)(None, logits.clone())
show_kept("先K后P - 第1步 top_k=5", k_step1)
k_first = TopPLogitsWarper(0.7)(None, k_step1)
show_kept("先K后P - 第2步 top_p=0.7", k_first)

# 2. 先 P 后 K
p_step1 = TopPLogitsWarper(0.7)(None, logits.clone())
show_kept("先P后K - 第1步 top_p=0.7", p_step1)
p_first = TopKLogitsWarper(5)(None, p_step1)
show_kept("先P后K - 第2步 top_k=5", p_first)
# ===模型的top10===
# 第1名：'The'概率为0.1406
# 第2名：'#'概率为0.1245
# 第3名：'Here'概率为0.1099
# 第4名：'Mrs'概率为0.0967
# 第5名：'Dr'概率为0.0854
# 第6名：'Mr'概率为0.0757
# 第7名：'A'概率为0.0277
# 第8名：'This'概率为0.0216
# 第9名：'**'概率为0.0149
# 第10名：'In'概率为0.0149
# 先K后P - 第1步 top_k=5 -> 存活 5 个词: ["'The'", "'#'", "'Here'", "'Mrs'", "'Dr'"]
# 先K后P - 第2步 top_p=0.7 -> 存活 4 个词: ["'The'", "'#'", "'Here'", "'Mrs'"]
# 先P后K - 第1步 top_p=0.7 -> 存活 10 个词: ["'The'", "'#'", "'Here'", "'Mrs'", "'Dr'", "'Mr'", "'A'", "'This'", "'Summary'", "'Since'"]
# 先P后K - 第2步 top_k=5 -> 存活 5 个词: ["'The'", "'#'", "'Here'", "'Mrs'", "'Dr'"]