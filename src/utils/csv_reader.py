import os
import re
import json
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd

def heuristic_column_mapping(columns: List[str]) -> Dict[str, str]:
    """
    Dynamically maps dataset column names to system keys using regex/substring heuristics.
    Keys returned: 'claim_id', 'conversation', 'images', 'user_id'
    """
    mapping = {}
    col_set = {c.lower(): c for c in columns}

    # 1. Claim ID mapping
    claim_id_patterns = [r'^claim_?id$', r'^id$', r'^claim_?no$', r'^claim_?number$', r'^case_?id$']
    for p in claim_id_patterns:
        for cl, c in col_set.items():
            if re.match(p, cl):
                mapping['claim_id'] = c
                break
        if 'claim_id' in mapping:
            break
    # Fallback for claim ID
    if 'claim_id' not in mapping:
        for cl, c in col_set.items():
            if 'id' in cl or 'num' in cl:
                mapping['claim_id'] = c
                break

    # 2. Conversation mapping
    conv_patterns = [r'^conversation$', r'^dialogue?$', r'^chat(_history)?$', r'^description$', r'^claim_?details$', r'^text$']
    for p in conv_patterns:
        for cl, c in col_set.items():
            if re.match(p, cl):
                mapping['conversation'] = c
                break
        if 'conversation' in mapping:
            break
    # Fallback for conversation
    if 'conversation' not in mapping:
        for cl, c in col_set.items():
            if 'conv' in cl or 'text' in cl or 'desc' in cl or 'chat' in cl or 'msg' in cl or 'message' in cl:
                mapping['conversation'] = c
                break

    # 3. Images mapping
    img_patterns = [r'^images$', r'^image_?paths?$', r'^image_?names?$', r'^image$', r'^photos?$', r'^file_?names?$']
    for p in img_patterns:
        for cl, c in col_set.items():
            if re.match(p, cl):
                mapping['images'] = c
                break
        if 'images' in mapping:
            break
    # Fallback for images
    if 'images' not in mapping:
        for cl, c in col_set.items():
            if 'img' in cl or 'photo' in cl or 'pic' in cl or 'image' in cl:
                mapping['images'] = c
                break

    # 4. User ID mapping
    user_patterns = [r'^user_?id$', r'^userid$', r'^username$', r'^customer_?id$', r'^policy_?id$', r'^user$', r'^customer$']
    for p in user_patterns:
        for cl, c in col_set.items():
            if re.match(p, cl):
                mapping['user_id'] = c
                break
        if 'user_id' in mapping:
            break
    # Fallback for user ID
    if 'user_id' not in mapping:
        for cl, c in col_set.items():
            if 'user' in cl or 'cust' in cl or 'member' in cl:
                mapping['user_id'] = c
                break

    # Fill in any missing required keys with first available column as fallback, just to prevent crashes
    required_keys = ['claim_id', 'conversation', 'images', 'user_id']
    used_cols = set(mapping.values())
    unused_cols = [c for c in columns if c not in used_cols]
    
    for key in required_keys:
        if key not in mapping and unused_cols:
            mapping[key] = unused_cols.pop(0)

    return mapping

def load_claims_and_history(
    claims_path: str,
    history_path: str,
    images_dir: str = "data/images"
) -> List[Dict[str, Any]]:
    """
    Loads the claims CSV, dynamically normalizes columns, joins it with user history,
    and returns a list of dictionaries with standard keys and normalized image paths.
    """
    if not os.path.exists(claims_path):
        raise FileNotFoundError(f"Claims CSV file not found: {claims_path}")

    claims_df = pd.read_csv(claims_path)
    
    # Identify column mappings
    col_map = heuristic_column_mapping(claims_df.columns.tolist())
    
    # Load user history if present
    history_map = {}
    if os.path.exists(history_path):
        try:
            history_df = pd.read_csv(history_path)
            hist_col_map = heuristic_column_mapping(history_df.columns.tolist())
            hist_user_col = hist_col_map.get('user_id')
            
            if hist_user_col:
                for _, row in history_df.iterrows():
                    user_key = str(row[hist_user_col]).strip()
                    # Capture all other columns as history info
                    history_map[user_key] = row.to_dict()
        except Exception as e:
            print(f"Warning: Failed to load user history from {history_path}: {e}")

    records = []
    
    claim_col = col_map.get('claim_id')
    conv_col = col_map.get('conversation')
    img_col = col_map.get('images')
    user_col = col_map.get('user_id')

    for _, row in claims_df.iterrows():
        claim_id = str(row[claim_col]) if claim_col in row else f"claim_{_}"
        conversation = str(row[conv_col]) if conv_col in row else ""
        raw_images = row[img_col] if img_col in row else ""
        user_id = str(row[user_col]) if user_col in row else "unknown_user"
        
        # Parse image names (could be comma separated, JSON list, or semicolon separated)
        image_list = []
        if pd.notna(raw_images) and str(raw_images).strip():
            raw_images_str = str(raw_images).strip()
            # Try loading as JSON list
            if raw_images_str.startswith('[') and raw_images_str.endswith(']'):
                try:
                    image_list = json.loads(raw_images_str)
                except Exception:
                    pass
            # Fall back to splitting by comma or semicolon
            if not image_list:
                image_list = [img.strip() for img in re.split(r'[,;]+', raw_images_str) if img.strip()]
        
        # Resolve to absolute/relative paths on disk
        resolved_image_paths = []
        for img_name in image_list:
            # If path is already absolute or relative to project, keep it, else prepend images_dir
            if os.path.exists(img_name):
                resolved_image_paths.append(img_name)
            else:
                possible_path = os.path.join(images_dir, img_name)
                # Clean path
                resolved_image_paths.append(possible_path)
        
        # Get user history context
        user_history = history_map.get(user_id, {})
        
        # Prepare standardized record
        record = {
            "claim_id": claim_id,
            "conversation": conversation,
            "image_paths": resolved_image_paths,
            "image_names": image_list,
            "user_id": user_id,
            "user_history": user_history,
            "raw_row": row.to_dict()  # Keep raw columns to rebuild output matching original schema
        }
        records.append(record)
        
    return records
