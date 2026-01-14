"""
Create Comparison Table from Results

This script aggregates results from Excel files in the result/ directory
and creates a comparison table similar to the paper's format: ACC(AUC)

Usage:
    python create_comparison_table.py
    python create_comparison_table.py --output_format latex
    python create_comparison_table.py --sites NYU UCLA UM USM
"""

import os
import sys
import glob
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import numpy as np

# Try to import xlrd for reading Excel files
try:
    import xlrd
    HAS_XLRD = True
except ImportError:
    HAS_XLRD = False
    print("[Warning] xlrd not installed. Trying openpyxl...")
    try:
        import openpyxl
        HAS_OPENPYXL = True
    except ImportError:
        HAS_OPENPYXL = False
        print("[Error] Neither xlrd nor openpyxl available. Please install one:")
        print("  pip install xlrd")
        print("  OR")
        print("  pip install openpyxl")

# Try pandas as alternative
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


def read_excel_xlrd(excel_path: str) -> Optional[Dict]:
    """Read Excel file using xlrd."""
    try:
        workbook = xlrd.open_workbook(excel_path)
        sheet = workbook.sheet_by_index(0)
        
        # Find average row
        for row_idx in range(sheet.nrows):
            row = sheet.row_values(row_idx)
            if len(row) > 0 and str(row[0]).lower() == 'average':
                return {
                    'precision': row[1] * 100 if len(row) > 1 and row[1] != '' else None,
                    'recall': row[2] * 100 if len(row) > 2 and row[2] != '' else None,
                    'accuracy': row[3] * 100 if len(row) > 3 and row[3] != '' else None,
                    'f1': row[4] * 100 if len(row) > 4 and row[4] != '' else None,
                    'auc': row[5] * 100 if len(row) > 5 and row[5] != '' else None,
                    'sensitivity': row[6] * 100 if len(row) > 6 and row[6] != '' else None,
                    'specificity': row[7] * 100 if len(row) > 7 and row[7] != '' else None
                }
        return None
    except Exception as e:
        print(f"[Error] Failed to read {excel_path}: {e}")
        return None


def read_excel_openpyxl(excel_path: str) -> Optional[Dict]:
    """Read Excel file using openpyxl."""
    try:
        workbook = openpyxl.load_workbook(excel_path, data_only=True)
        sheet = workbook.active
        
        # Find average row
        for row in sheet.iter_rows(values_only=True):
            if row and str(row[0]).lower() == 'average':
                return {
                    'precision': row[1] * 100 if row[1] is not None and row[1] != '' else None,
                    'recall': row[2] * 100 if row[2] is not None and row[2] != '' else None,
                    'accuracy': row[3] * 100 if row[3] is not None and row[3] != '' else None,
                    'f1': row[4] * 100 if row[4] is not None and row[4] != '' else None,
                    'auc': row[5] * 100 if row[5] is not None and row[5] != '' else None,
                    'sensitivity': row[6] * 100 if row[6] is not None and row[6] != '' else None,
                    'specificity': row[7] * 100 if row[7] is not None and row[7] != '' else None
                }
        return None
    except Exception as e:
        print(f"[Error] Failed to read {excel_path}: {e}")
        return None


def read_excel_pandas(excel_path: str) -> Optional[Dict]:
    """Read Excel file using pandas."""
    try:
        df = pd.read_excel(excel_path, header=None)
        
        # Find average row
        for idx, row in df.iterrows():
            if pd.notna(row.iloc[0]) and str(row.iloc[0]).lower() == 'average':
                return {
                    'precision': float(row.iloc[1]) * 100 if pd.notna(row.iloc[1]) else None,
                    'recall': float(row.iloc[2]) * 100 if pd.notna(row.iloc[2]) else None,
                    'accuracy': float(row.iloc[3]) * 100 if pd.notna(row.iloc[3]) else None,
                    'f1': float(row.iloc[4]) * 100 if pd.notna(row.iloc[4]) else None,
                    'auc': float(row.iloc[5]) * 100 if pd.notna(row.iloc[5]) else None,
                    'sensitivity': float(row.iloc[6]) * 100 if pd.notna(row.iloc[6]) else None,
                    'specificity': float(row.iloc[7]) * 100 if pd.notna(row.iloc[7]) else None
                }
        return None
    except Exception as e:
        print(f"[Error] Failed to read {excel_path}: {e}")
        return None


def read_excel_file(excel_path: str) -> Optional[Dict]:
    """Read Excel file using available library."""
    if HAS_XLRD:
        return read_excel_xlrd(excel_path)
    elif HAS_OPENPYXL:
        return read_excel_openpyxl(excel_path)
    elif HAS_PANDAS:
        return read_excel_pandas(excel_path)
    else:
        print(f"[Error] No Excel reading library available for {excel_path}")
        return None


def find_latest_result_per_site(result_dir: str, site: str) -> Optional[Dict]:
    """
    Find the most recent result file for a site and extract metrics.
    
    Args:
        result_dir: Base result directory
        site: Site name
    
    Returns:
        Dictionary with metrics or None
    """
    # Search in site directory
    site_dir = os.path.join(result_dir, site)
    if not os.path.exists(site_dir):
        return None
    
    # Find all Excel files for this site
    excel_files = []
    for root, dirs, files in os.walk(site_dir):
        for file in files:
            if file.endswith('.xlsx'):
                excel_files.append(os.path.join(root, file))
    
    if not excel_files:
        return None
    
    # Sort by modification time (most recent first)
    excel_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    
    # Try to read the most recent file
    for excel_file in excel_files:
        metrics = read_excel_file(excel_file)
        if metrics and metrics.get('accuracy') is not None and metrics.get('auc') is not None:
            return metrics
    
    return None


def get_site_sample_count(site: str) -> Optional[int]:
    """
    Get number of samples for a site from data files.
    
    Args:
        site: Site name
    
    Returns:
        Number of samples or None
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_paths = [
        os.path.join(base_dir, 'BrainPrompt', 'data', 'correlation', site, f'{site}_15_site_Y1.npy'),
        os.path.join(base_dir, 'data', 'correlation', site, f'{site}_15_site_Y1.npy'),
    ]
    
    for data_path in data_paths:
        if os.path.exists(data_path):
            try:
                y = np.load(data_path)
                return len(y)
            except:
                pass
    
    return None


def create_comparison_table(result_dir: str = './result', 
                            sites: Optional[List[str]] = None,
                            output_format: str = 'markdown') -> str:
    """
    Create comparison table from results.
    
    Args:
        result_dir: Directory containing result files
        sites: List of sites to include (None = all available)
        output_format: 'markdown', 'latex', or 'text'
    
    Returns:
        Formatted table string
    """
    # Default sites (matching paper table)
    if sites is None:
        sites = ['CMU', 'SBL', 'Olin', 'SDSU', 'Caltech', 'Stanford', 'Trinity', 
                'KKI', 'MaxMun', 'Yale', 'Pitt', 'Leuven', 'NYU', 'UCLA', 'UM', 'USM']
    
    # Collect results
    results = {}
    site_counts = {}
    
    print(f"[Info] Scanning results in {result_dir}...")
    for site in sites:
        metrics = find_latest_result_per_site(result_dir, site)
        if metrics:
            results[site] = metrics
            site_counts[site] = get_site_sample_count(site)
            print(f"  ✓ {site}: ACC={metrics['accuracy']:.2f}%, AUC={metrics['auc']:.2f}%")
        else:
            print(f"  ✗ {site}: No results found")
    
    if not results:
        return "[Error] No results found!"
    
    # Calculate average
    avg_acc = np.mean([r['accuracy'] for r in results.values()])
    avg_auc = np.mean([r['auc'] for r in results.values()])
    
    # Format table
    if output_format == 'latex':
        return create_latex_table(results, site_counts, avg_acc, avg_auc)
    elif output_format == 'markdown':
        return create_markdown_table(results, site_counts, avg_acc, avg_auc)
    else:
        return create_text_table(results, site_counts, avg_acc, avg_auc)


def create_markdown_table(results: Dict, site_counts: Dict, avg_acc: float, avg_auc: float) -> str:
    """Create markdown table."""
    lines = []
    lines.append("## Comparison Table: BrainPromptGAT Results")
    lines.append("")
    lines.append("| Site | Num | ACC(AUC) |")
    lines.append("|------|-----|----------|")
    
    # Sort sites (you can customize this order)
    sorted_sites = sorted(results.keys())
    
    for site in sorted_sites:
        metrics = results[site]
        num = site_counts.get(site, '-')
        acc = metrics['accuracy']
        auc = metrics['auc']
        lines.append(f"| {site} | {num} | {acc:.2f}({auc:.2f}) |")
    
    # Average row
    lines.append(f"| Avg | - | **{avg_acc:.2f}({avg_auc:.2f})** |")
    lines.append("")
    
    return "\n".join(lines)


def create_latex_table(results: Dict, site_counts: Dict, avg_acc: float, avg_auc: float) -> str:
    """Create LaTeX table."""
    lines = []
    lines.append("\\begin{table}[!t]")
    lines.append("\\centering")
    lines.append("\\caption{Performance Comparison: BrainPromptGAT}")
    lines.append("\\label{tab:comparison}")
    lines.append("\\begin{tabular}{c|c|c}")
    lines.append("\\toprule")
    lines.append("\\textbf{Site} & \\textbf{Num} & \\textbf{ACC(AUC)} \\\\")
    lines.append("\\midrule")
    
    sorted_sites = sorted(results.keys())
    for site in sorted_sites:
        metrics = results[site]
        num = site_counts.get(site, '-')
        acc = metrics['accuracy']
        auc = metrics['auc']
        lines.append(f"{site} & {num} & {acc:.2f}({auc:.2f}) \\\\")
    
    lines.append("\\midrule")
    lines.append(f"\\textbf{{Avg}} & - & \\textbf{{{avg_acc:.2f}({avg_auc:.2f})}} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    
    return "\n".join(lines)


def create_text_table(results: Dict, site_counts: Dict, avg_acc: float, avg_auc: float) -> str:
    """Create plain text table."""
    lines = []
    lines.append("=" * 60)
    lines.append("Comparison Table: BrainPromptGAT Results")
    lines.append("=" * 60)
    lines.append(f"{'Site':<12} {'Num':<6} {'ACC(AUC)':<15}")
    lines.append("-" * 60)
    
    sorted_sites = sorted(results.keys())
    for site in sorted_sites:
        metrics = results[site]
        num = site_counts.get(site, '-')
        acc = metrics['accuracy']
        auc = metrics['auc']
        lines.append(f"{site:<12} {str(num):<6} {acc:.2f}({auc:.2f})")
    
    lines.append("-" * 60)
    lines.append(f"{'Avg':<12} {'-':<6} {avg_acc:.2f}({avg_auc:.2f})")
    lines.append("=" * 60)
    
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description='Create comparison table from results')
    parser.add_argument('--result_dir', type=str, default='./result',
                       help='Directory containing result files')
    parser.add_argument('--sites', type=str, nargs='+', default=None,
                       help='Specific sites to include (default: all)')
    parser.add_argument('--output_format', type=str, choices=['markdown', 'latex', 'text'],
                       default='markdown', help='Output format')
    parser.add_argument('--output_file', type=str, default=None,
                       help='Save output to file (default: print to stdout)')
    
    args = parser.parse_args()
    
    # Check if Excel reading library is available
    if not (HAS_XLRD or HAS_OPENPYXL or HAS_PANDAS):
        print("[Error] No Excel reading library available!")
        print("Please install one of:")
        print("  pip install xlrd")
        print("  pip install openpyxl")
        print("  pip install pandas")
        return
    
    # Create table
    table = create_comparison_table(
        result_dir=args.result_dir,
        sites=args.sites,
        output_format=args.output_format
    )
    
    # Output
    if args.output_file:
        with open(args.output_file, 'w') as f:
            f.write(table)
        print(f"\n[Output] Table saved to {args.output_file}")
    else:
        print("\n" + table)


if __name__ == '__main__':
    main()
