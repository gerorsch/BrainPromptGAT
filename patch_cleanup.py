import sys

def patch():
    file_path = 'gnn_baseline_train.py'
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    new_lines = []
    inserted = False
    for line in lines:
        if "ts_result = [['kfold_index'" in line and not inserted:
            # Insert cleanup code with 8 spaces indent
            new_lines.append("        # Cleanup memory\n")
            new_lines.append("        del model\n")
            new_lines.append("        del optimizer\n")
            new_lines.append("        if torch.cuda.is_available():\n")
            new_lines.append("            torch.cuda.empty_cache()\n")
            new_lines.append("        \n")
            inserted = True
        new_lines.append(line)
        
    with open(file_path, 'w') as f:
        f.writelines(new_lines)
    print("Patched gnn_baseline_train.py successfully.")

if __name__ == "__main__":
    patch()
