import json

def remove_user_questions(input_file, output_file):
    """
    Remove user questions from JSONL file, keeping only system and assistant messages.
    
    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file
    """
    processed_count = 0
    
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:
        
        for line_num, line in enumerate(infile, 1):
            line = line.strip()
            if not line:  # Skip empty lines
                continue
            
            try:
                # Parse JSON
                data = json.loads(line)
                
                # Filter out user messages
                filtered_messages = [
                    msg for msg in data['messages'] 
                    if msg['role'] != 'user'
                ]
                
                # Update the messages
                data['messages'] = filtered_messages
                
                # Write to output file
                outfile.write(json.dumps(data, ensure_ascii=False) + '\n')
                processed_count += 1
                
                if processed_count % 10000 == 0:
                    print(f"Processed {processed_count} samples...")
                
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
                continue
            except KeyError as e:
                print(f"Missing key on line {line_num}: {e}")
                continue
    
    print(f"\nDone! Processed {processed_count} samples.")
    print(f"Output saved to: {output_file}")

if __name__ == "__main__":
    input_file = "goemotions_clean_instruct.jsonl"
    output_file = "goemotions_clean_instruct_no_questions.jsonl"
    
    remove_user_questions(input_file, output_file)