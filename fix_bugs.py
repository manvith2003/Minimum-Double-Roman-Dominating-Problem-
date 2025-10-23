#!/usr/bin/env python3
"""Quick fix for the 3 bugs"""

import fileinput
import sys

fixes = [
    # Fix 1: random_tree -> random_labeled_tree
    ('mdrdp_dataset_gen.py', 'nx.random_tree(n, seed=42+n)', 'nx.random_labeled_tree(n, seed=42+n)'),
]

for filename, old, new in fixes:
    try:
        with open(filename, 'r') as f:
            content = f.read()
        
        if old in content:
            content = content.replace(old, new)
            with open(filename, 'w') as f:
                f.write(content)
            print(f"✓ Fixed {filename}")
        else:
            print(f"⚠ Could not find pattern in {filename}")
    except Exception as e:
        print(f"✗ Error fixing {filename}: {e}")