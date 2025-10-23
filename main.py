from dotenv import load_dotenv
from transformers import pipeline
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

pipe = pipeline("text-generation", model="distilbert/distilgpt2")

print('1st')
tokenizer = AutoTokenizer.from_pretrained("distilbert/distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilbert/distilgpt2")
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

text="ஒரு நாளில்"
inputs = tokenizer(text, return_tensors="pt")
outputs = model.generate(inputs.input_ids, max_new_tokens=100)
print(tokenizer.decode(outputs[0],skip_special_tokens=True))
print('2nd')
raw_data = load_dataset("tniranjan/aitamilnadu_tamil_stories_no_instruct", split="train[:1000]")
data = raw_data.train_test_split(test_size=0.95)

print('3rd')
