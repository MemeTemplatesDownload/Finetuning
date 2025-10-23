from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from transformers import Trainer
from datasets import load_dataset

model = AutoModelForCausalLM.from_pretrained('TinyLlama/TinyLlama-1.1B-Chat-v1.0')
tokenizer = AutoTokenizer.from_pretrained(model)

dataset = load_dataset('3599234718TNTET Paper I.pdf')
tokenized_data = tokenizer(dataset['text'], truncation=True, padding='max_length', max_length=512)
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=32,
    save_steps=10_000,
    save_total_limit=2,
    learning_rate=5e-5,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_data
)   
trainer.train()
model.save_pretrained('./fine_tuned_model')