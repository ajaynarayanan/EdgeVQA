import argparse
import json
from tqdm import tqdm 
from qwen_vl_utils import process_vision_info
from peft import PeftModel
from edgevqa.constants import HF_DATASET_ROOT_PATH, MODEL_ID, SYSTEM_PROMPT
from edgevqa.data_utils import load_vizwiz_hf, format_row_to_messages
from edgevqa.modeling import load_model_and_processor
from edgevqa.eval_utils import evaluate_results

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default=HF_DATASET_ROOT_PATH)
    ap.add_argument("--fine_tuned_model_path", default="checkpoints/edgevqa_sft/checkpoint-12315")
    ap.add_argument("--results-path", default="results/checkpoint-12315.json")

    return ap.parse_args()

def main():
    args = parse_args()

    # 1) Load your on-disk HF dataset
    ds = load_vizwiz_hf(args.dataset_root)

    # 2) load the model
    model, processor = load_model_and_processor(MODEL_ID, load_in_4bit=True, bf16=True)
    # use base model only if fine tuned path is empty
    if args.fine_tuned_model_path != "":
        print("Using fine-tuned model!")
        model = PeftModel.from_pretrained(model, args.fine_tuned_model_path)

    results = []
    # Process each sample
    for idx, row in tqdm(enumerate(ds["test"]), total=len((ds["test"]))):
        
        sample = format_row_to_messages(row)
        # change the system prompt 
        sample[0]['content'][0]['text'] = "Answer with a short phrase (<=5 words). If the image does not provide enough information, output exactly: unanswerable"
        # # remove golden answer from sample, and use that for inference 
        test_data = sample[:-1]
        text = processor.apply_chat_template(test_data[:2], tokenize=False, add_generation_prompt=True)

        # Ensure image token is in text
        image_token = processor.image_token
        if image_token not in text:
            text += f" {image_token}"

        # Process image input and ensure correct format
        image_inputs, _ = process_vision_info(test_data)

        if not image_inputs:
            print(f"⚠️ No images found for sample {idx}. Skipping.")
            continue  # Skip if no valid image

        # Prepare inputs
        inputs = processor(
            text=[text],
            images=image_inputs,
            return_tensors="pt",
        ).to("cuda")

        # Generate response
        generated_ids = model.generate(**inputs, max_new_tokens=128)  # Reduce token count
        generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]

        # Decode output
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        # save the content to json 
        results.append({"input": test_data, "output": output_text[0], "row": row})

    print(f"Done generating output for {len(results)}")

    with open(args.results_path, "w") as json_file:
        json.dump(results, json_file, indent=4)

    print(evaluate_results(results))


if __name__ == "__main__":
    main()
