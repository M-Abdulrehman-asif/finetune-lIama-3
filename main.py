import utils.clients
import utils.http_session
import utils.transport
import utils.session
from huggingface_hub import InferenceClient

from huggingface_hub import login
login("")

from huggingface_hub import InferenceClient

# Use LLaMA 3 Inference API
client = InferenceClient("meta-llama/Meta-Llama-3-8B", token="")

response = client.text_generation(
    "What is the capital of Pakistan?",
    max_new_tokens=100,
    temperature=0.7
)

print(response)

from datasets import load_dataset

# Load the Alpaca Cleaned dataset
dataset = load_dataset("yahma/alpaca-cleaned")

print(dataset)

def format_example(example):
    if example["input"]:
        prompt = f"Instruction: {example['instruction']}\nInput: {example['input']}\nResponse:"
    else:
        prompt = f"Instruction: {example['instruction']}\nResponse:"
    return {
        "prompt": prompt,
        "completion": example["output"]
    }

formatted_dataset = dataset["train"].map(format_example)
print(formatted_dataset[0])

from datasets import DatasetDict

# push dataset to your own repo
dataset.push_to_hub("manistart/alpaca-cleaned-formatted")

