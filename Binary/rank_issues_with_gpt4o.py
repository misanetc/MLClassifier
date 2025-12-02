#!/usr/bin/env python3
"""
Rank issues using GPT-4o based on title and description.
The script reads a CSV file with issues and uses GPT-4o to assign a ranking score to each issue.
Focuses on CUP (Candidate for University Projects) issues - issues suitable for university student projects.
"""

import pandas as pd
from openai import OpenAI
import time
import argparse
import sys
from typing import Dict
import re

# Initialize OpenAI client
client = OpenAI()

# Few-shot examples for ranking CUP issues
# These are from the original classification scripts - using binary labels (CUP/NOT CUP)
few_shot_examples = [
    # CUP examples
    {
        "input": "Title: Add mass addition of bib information\nDescription: In short: https://docs.jabref.org/advanced/how-to-expand-firstnames for many entries ... Read on at https://devdocs.jabref.org/code-howtos/fetchers.html to learn about the fetchers.",
        "label": "CUP"
    },
    {
        "input": "Title: citation key generator gives no date in the key for In-* entries (crossref)\nDescription: I need to manually add the date to the entry to get an [Author][Date] citation key. I would like a way to have the generator pull the [Date] value from the crossref entry.",
        "label": "CUP"
    },
    {
        "input": "Title: Enhance customization of entry types\nDescription: As user, I want to create a new entry type. For example, a new entry type 'Person' with 'name' and 'googlescholar' as fields. JabRef offers advanced field handling for names, URLs, and more.",
        "label": "CUP"
    },
    {
        "input": "Title: Rich diff for group changes (diffs)\nDescription: When a library is modified externally, the group diff is very small.  To reproduce:  1. Create a new library with a few groups and assign some entries to them 2. Outside of JabRef, open the bib file in a text editor, scroll down to the end of JabRef and modify the group structure, e.g., change the group name or add new group by copy and paste 3. Wait for the dialog 'This library has been modified by another program' 4. Click on Review Changes 5.  See the metadata like in the screenshot  The line 'Modified groups tree' is generated from the object org.jabref.logic.bibtex.comparator.GroupDiff. This class should be refined to show a 'real' diff.",
        "label": "CUP"
    },
    {
        "input": "Title: Add support of BibLaTeX extended name format\nDescription: JabRef should support importing entries with BibLaTeX extended name format for author names.",
        "label": "CUP"
    },
    # NOT CUP examples
    {
        "input": "Title: search for x, then generate/add new entry, search filter is lost\nDescription: JabRef 5.3--2021-06-08--9d1c448 Linux 5.12.9-300.fc34.x86_64 amd64  Java 16.0.1  JavaFX 16+8  *Use case* I search for an entry with author name X. Then I find I do not have the desired publication in the database. Therefore I generate a new entry. At this point the search/filter is removed.  *what should be different?* I would not expect the search filter to be cleared.",
        "label": "NOT CUP"
    },
    {
        "input": "Title: Workflows are referencing vulnerable actions\nDescription: As part of the university research ... we noticed that one or many of the workflows ... are referencing vulnerable versions of third-party actions.",
        "label": "NOT CUP"
    },
    {
        "input": "Title: Using Web Search results in being banned from Google Scholar\nDescription: I recently used JabRef's web search function against Google Scholar to find some references. I sucessfully imported 2-3, however soon afterward the tool stopped working. I then manually searched Google Scholar, only to be issued with a HTTP 403, and some reference to Google's terms of service.  Let me be clear: this is likely not a JabRef bug, but a Google one.",
        "label": "NOT CUP"
    },
    {
        "input": "Title: Readstatus: in dedicated field but also in keywords\nDescription: JabRef 5.0--2020-03-06--2e6f433 Linux 4.9.0-12-amd64 amd64  Java 13.0.2  When setting the 'ReadStatus' of an entry (to 'read' or to 'skimmed'), the status is saved in the 'readstatus' field (which makes sense), but also in the 'keywords' field (which looks weird).",
        "label": "NOT CUP"
    },
    {
        "input": "Title: Publish releases to new Windows Store\nDescription: Microsoft announced that it will be possible to add Win32 (including java) applications to the new Windows (11?) store, see https://blogs.windows.com/windowsexperience/2021/06/24/building-a-new-open-microsoft-store-on-windows-11/ for the press release.",
        "label": "NOT CUP"
    }
]


def build_batch_ranking_prompt(all_issues: list) -> str:
    """
    Build a prompt for GPT-4o to score ALL issues together with relative comparisons.
    This should produce better differentiation than independent scoring.
    """
    instructions = (
        "You are an expert at evaluating GitHub issues for their suitability as Candidates for University Projects (CUP).\n\n"
        "CUP issue is one that is suitable for university student projects: it is pedagogically appropriate and technically feasible.\n"
        "A CUP issue is one that:\n"
        "- Has a clear description with use case\n"
        "- Has very narrow scope (code to be touched is very local)\n"
        "- Involves concepts understandable outside the application\n"
        "- Has existing framework, similar classes, or examples to reference\n"
        "- Has clear target and scope, even if some implementation details are flexible\n"
        "Below are examples from the original classification task:\n\n"
    )
    
    # Add few-shot examples with binary labels
    for example in few_shot_examples:
        instructions += f"Issue:\n{example['input']}\nLabel: {example['label']}\n\n"
    
    num_issues = len(all_issues)
    issue_numbers_list = [issue['issue_number'] for issue in all_issues]
    instructions += (
        f"Now evaluate ALL {num_issues} issues below and:\n"
        "1. RANK them from best to worst CUP candidate (relative comparison)\n"
        "2. Classify each issue as CUP (1) or NOT CUP (0)\n\n"
        "CRITICAL: Rank these issues RELATIVELY to each other - compare them and create a strict ordering.\n\n"
        "Return a JSON object with two keys:\n"
        f"- \"ranking\": an array with EXACTLY these {num_issues} issue numbers in ranked order (best first): {issue_numbers_list}\n"
        f"- \"classification\": an object mapping each issue number to 1 (CUP) or 0 (NOT CUP), e.g., {{\"4783\": 0, \"3706\": 1, ...}}\n\n"
        "CRITICAL REQUIREMENTS:\n"
        f"- \"ranking\" array must contain EXACTLY {num_issues} issue numbers (no more, no less)\n"
        "- Each issue number must appear exactly once in the ranking array (no duplicates)\n"
        "- All issue numbers from the list above must be included in the ranking array\n"
        f"- Ranked from best CUP candidate (position 1) to worst (position {num_issues})\n"
        f"- \"classification\" object must contain all {num_issues} issue numbers as keys\n"
        "- Each value in \"classification\" must be either 1 (CUP) or 0 (NOT CUP)\n"
        "- Format: {{\"ranking\": [issue1, issue2, ...], \"classification\": {{\"issue1\": 0, \"issue2\": 1, ...}}}}\n\n"
        "Issues to rank and classify:\n\n"
    )
    
    # Add all issues
    for issue in all_issues:
        instructions += f"{issue['formatted']}\n\n"
    
    instructions += "\nReturn the JSON object now:"
    
    return instructions


def build_ranking_prompt(title: str, description: str, labels: str = "") -> str:
    """
    Build a prompt for GPT-4o to score/rank a single issue as a CUP candidate.
    Uses few-shot examples to guide the ranking.
    """
    # Format the issue text
    issue_text = f"Title: {title}\nDescription: {description}"
    if labels:
        issue_text += f"\nLabels: {labels}"
    
    # Build the prompt with few-shot examples
    instructions = (
        "You are an expert at evaluating GitHub issues for their suitability as Candidates for University Projects (CUP).\n\n"
        "CUP issue is one that is suitable for university student projects: it is pedagogically appropriate and technically feasible.\n"
        "A CUP issue is one that:\n"
        "- Has a clear description with use case\n"
        "- Has very narrow scope (code to be touched is very local)\n"
        "- Involves concepts understandable outside the application\n"
        "- Has existing framework, similar classes, or examples to reference\n"
        "- Has clear target and scope, even if some implementation details are flexible\n"
        "Below are examples from the original classification task:\n\n"
    )
    
    # Add few-shot examples with binary labels
    for example in few_shot_examples:
        instructions += f"Issue:\n{example['input']}\nLabel: {example['label']}\n\n"
    
    # Add the issue to be ranked
    instructions += f"Issue:\n{issue_text}\nScore:"
    
    return instructions


def rank_single_issue(title: str, description: str, labels: str, idx: int, total: int, max_retries: int = 3) -> Dict:
    """
    Rank a single issue using GPT-4o.
    Returns a dictionary with ranking information (only ranking and score).
    Includes retry logic for rate limit errors.
    """
    # Handle missing/NaN values
    title = str(title) if pd.notna(title) else ""
    description = str(description) if pd.notna(description) else ""
    labels = str(labels) if labels else ""
    
    prompt = build_ranking_prompt(title, description, labels)
    
    # Retry logic for rate limits
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,  # Small temperature to allow some variation while maintaining consistency
            )
            
            content = response.choices[0].message.content.strip()
            
            # Extract score from response - support both integers and decimals
            # Match numbers like 85, 87.5, 90.0, etc.
            # Pattern: optional digits, optional decimal point, optional digits
            numbers = re.findall(r'\b(\d+\.?\d*)\b', content)
            if numbers:
                score = float(numbers[0])
                # Ensure score is in valid range
                score = max(0.0, min(100.0, score))
            else:
                print(f"Warning: Could not extract score for issue {idx + 1}. Response: {content[:100]}. Using 50.0")
                score = 50.0
            
            return {
                "score": score
            }
        
        except Exception as e:
            error_str = str(e).lower()
            
            # Check for rate limit errors
            if "rate limit" in error_str or "429" in error_str or "quota" in error_str:
                if attempt < max_retries - 1:
                    # Exponential backoff: wait longer with each retry
                    wait_time = (2 ** attempt) * 60  # 60s, 120s, 240s
                    print(f"Rate limit hit for issue {idx + 1}. Waiting {wait_time}s before retry {attempt + 1}/{max_retries}...")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f"Rate limit error for issue {idx + 1} after {max_retries} retries. Skipping.")
                    return {
                        "score": 0.0
                    }
            else:
                # Other errors - don't retry
                print(f"Error ranking issue {idx + 1}: {e}")
                return {
                    "score": 0.0
                }
    
    # Should not reach here, but just in case
    return {
        "score": 0.0
    }


def rank_all_issues_together(df: pd.DataFrame, batch_size: int = 25, max_retries: int = 3) -> pd.DataFrame:
    """
    Rank ALL issues together in batches for relative comparison.
    Uses batches of ~100 issues to fit within token limits while still allowing relative comparison.
    """
    import json
    
    total = len(df)
    num_batches = (total + batch_size - 1) // batch_size
    print(f"Ranking all {total} issues in {num_batches} batches of ~{batch_size} issues each...")
    print("This allows relative comparison within batches and should reduce score clustering.")
    print("=" * 80)
    
    # Process in batches
    all_results = []
    global_rank_offset = 0  # Track position across batches for global ranking
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, total)
        batch_df = df.iloc[start_idx:end_idx]
        
        print(f"\nProcessing batch {batch_idx + 1}/{num_batches} (issues {start_idx + 1}-{end_idx})...")
        
        # Format issues in this batch
        batch_issues = []
        for idx, row in batch_df.iterrows():
            title = str(row.get('title', '')) if pd.notna(row.get('title')) else ""
            description = str(row.get('description', '')) if pd.notna(row.get('description')) else ""
            
            # Extract labels
            label_columns = [col for col in df.columns if col not in ['number', 'title', 'state', 'created_at', 'description', 'is_cup']]
            active_labels = [col for col in label_columns if row.get(col) == True or row.get(col) == 1 or row.get(col) == 'TRUE']
            labels_text = ', '.join(active_labels) if active_labels else 'no labels'
            
            issue_number = row.get('number', idx)
            
            # Format issue (truncate description if too long)
            desc_truncated = description[:500] if len(description) > 500 else description
            formatted = f"#{issue_number}: {title}\nDescription: {desc_truncated}"
            if labels_text != 'no labels':
                formatted += f"\nLabels: {labels_text}"
            
            batch_issues.append({
                'issue_number': issue_number,
                'formatted': formatted,
                'title': title,
                '_original_index': idx
            })
        
        prompt = build_batch_ranking_prompt(batch_issues)
        
        # Try API call with retries
        batch_scores = None
        batch_classifications = None
        for attempt in range(max_retries):
            try:
                response = client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3,
                )
                
                content = response.choices[0].message.content.strip()
                
                # Remove markdown code blocks if present
                if content.startswith("```json"):
                    content = content[7:]
                if content.startswith("```"):
                    content = content[3:]
                if content.endswith("```"):
                    content = content[:-3]
                content = content.strip()
                
                # Parse JSON - expect object with "ranking" and "classification"
                try:
                    result_obj = json.loads(content)
                    if not isinstance(result_obj, dict):
                        raise ValueError("Expected JSON object with 'ranking' and 'classification' keys")
                    
                    # Extract ranking array
                    if 'ranking' not in result_obj:
                        raise ValueError("Missing 'ranking' key in response")
                    ranked_list = result_obj['ranking']
                    if not isinstance(ranked_list, list):
                        raise ValueError("'ranking' must be an array")
                    
                    # Extract classification dict
                    if 'classification' not in result_obj:
                        raise ValueError("Missing 'classification' key in response")
                    classification_dict = result_obj['classification']
                    if not isinstance(classification_dict, dict):
                        raise ValueError("'classification' must be an object")
                    
                except (json.JSONDecodeError, ValueError) as e:
                    print(f"  Error parsing JSON: {e}")
                    print(f"  Response preview: {content[:500]}...")
                    if attempt < max_retries - 1:
                        print(f"  Retrying... (attempt {attempt + 2}/{max_retries})")
                        time.sleep(2)
                        continue
                    else:
                        raise
                
                # Convert ranked list to ranks (1-based ranking)
                # Create mapping: issue_number -> rank position
                batch_ranks = {}
                batch_issues_set = {issue['issue_number'] for issue in batch_issues}
                batch_issues_list = [issue['issue_number'] for issue in batch_issues]
                
                # Validate and assign ranks
                seen_issues = set()
                valid_ranked = []
                
                for issue_val in ranked_list:
                    # Handle both string and int issue numbers
                    try:
                        issue_num = int(issue_val)
                    except (ValueError, TypeError):
                        continue  # Skip invalid entries
                    
                    if issue_num not in batch_issues_set:
                        continue  # Skip issues not in this batch
                    
                    if issue_num in seen_issues:
                        continue  # Skip duplicates
                    
                    seen_issues.add(issue_num)
                    valid_ranked.append(issue_num)
                
                # If we're missing issues, we need to add them
                missing_issues = batch_issues_set - seen_issues
                if missing_issues:
                    # Add missing issues at the end in their original order
                    for issue_num in batch_issues_list:
                        if issue_num in missing_issues:
                            valid_ranked.append(issue_num)
                    
                    print(f"  ⚠️  Warning: {len(missing_issues)} issues missing from ranked list (added at end)")
                
                # Now assign ranks based on the complete list (global ranking across all batches)
                batch_ranks = {}
                for rank_position, issue_num in enumerate(valid_ranked, start=1):
                    # Use global rank: rank within batch + offset from previous batches
                    global_rank = global_rank_offset + rank_position
                    batch_ranks[issue_num] = global_rank
                
                # Store global ranks directly (we'll convert to scores at the end for all batches together)
                # This ensures we can properly merge rankings across batches
                batch_scores = {}
                batch_classifications = {}
                
                # Process all issues in batch (including missing ones)
                for issue_num in batch_issues_list:
                    if issue_num in batch_ranks:
                        batch_scores[issue_num] = batch_ranks[issue_num]
                    else:
                        # Missing from ranking - assign worst rank
                        batch_scores[issue_num] = global_rank_offset + len(batch_issues)
                    
                    # Store classification (convert to int, default to 0 if missing)
                    issue_num_str = str(issue_num)
                    if issue_num_str in classification_dict:
                        batch_classifications[issue_num] = int(classification_dict[issue_num_str])
                    elif issue_num in classification_dict:
                        batch_classifications[issue_num] = int(classification_dict[issue_num])
                    else:
                        # Default to 0 if classification missing
                        batch_classifications[issue_num] = 0
                        print(f"  ⚠️  Warning: Missing classification for issue #{issue_num}, defaulting to 0")
                
                # Update global rank offset for next batch
                global_rank_offset += len(batch_issues)
                
                print(f"  ✅ Ranked and classified {len(batch_issues)} issues")
                break
                
            except Exception as e:
                error_str = str(e).lower()
                if "rate limit" in error_str or "429" in error_str:
                    wait_time = (2 ** attempt) * 60
                    print(f"  Rate limit hit. Waiting {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                elif attempt < max_retries - 1:
                    print(f"  Error: {e}. Retrying...")
                    time.sleep(2)
                    continue
                else:
                    raise
        
        if batch_scores is None or batch_classifications is None:
            raise Exception(f"Failed to score batch {batch_idx + 1} after all retries")
        
        # Add batch results
        for issue in batch_issues:
            issue_num = issue['issue_number']
            all_results.append({
                'score': batch_scores[issue_num],
                'is_cup': batch_classifications.get(issue_num, 0),
                '_issue_number': issue_num,
                '_title': issue['title'],
                '_original_index': issue['_original_index']
            })
        
        # Small delay between batches
        if batch_idx < num_batches - 1:
            time.sleep(1)
    
    print(f"\n✅ Successfully ranked all {len(all_results)} issues!")
    
    # Create results dataframe
    results_df = pd.DataFrame(all_results)
    
    # At this point, each batch has given ranks 1-N within its batch
    # But we need a global ranking. Since batches are processed sequentially,
    # we can't perfectly compare across batches, but we can ensure strict ordering
    # by sorting by the batch rank and then assigning global ranks
    
    # Sort by score (which contains global rank) ascending, then by _issue_number for tie-breaking
    results_df = results_df.sort_values(['score', '_issue_number'], ascending=[True, True]).reset_index(drop=True)
    
    # Assign strict global ranking (1-based) - no ties, each issue gets unique rank
    results_df['ranking'] = range(1, len(results_df) + 1)
    
    # Convert ranks to scores for display (inverse: rank 1 = 100, rank N = lower)
    # This ensures scores are unique too
    total_issues = len(results_df)
    results_df['score'] = results_df['ranking'].apply(
        lambda rank: 100.0 - (rank - 1) * (100.0 / total_issues)
    )
    
    # Store metadata for display
    display_data = {
        'issue_numbers': results_df['_issue_number'].tolist(),
        'titles': results_df['_title'].tolist()
    }
    
    # Rename _issue_number to issue_number for final output
    results_df['issue_number'] = results_df['_issue_number']
    
    # Keep ranking, score, issue_number, and is_cup columns for final output
    final_columns = ['ranking', 'score', 'issue_number', 'is_cup']
    results_df = results_df[final_columns]
    
    # Store display data
    results_df.attrs['_display_data'] = display_data
    
    return results_df


def rank_issues_batch(df: pd.DataFrame, delay: float = 1.2) -> pd.DataFrame:
    """
    Rank all issues in the dataframe.
    Returns only ranking and score columns.
    """
    results = []
    total = len(df)
    
    # Calculate estimated time
    estimated_minutes = (total * delay) / 60
    estimated_hours = estimated_minutes / 60
    
    print(f"Ranking {total} issues with GPT-4o...")
    print(f"Estimated time: ~{estimated_minutes:.1f} minutes ({estimated_hours:.2f} hours)")
    print(f"Rate: ~{60/delay:.1f} requests/minute (delay: {delay}s)")
    print("=" * 80)
    
    start_time = time.time()
    
    for idx, row in df.iterrows():
        title = row.get('title', '')
        description = row.get('description', '')
        
        # Extract labels (columns that are True/1) - similar to other scripts
        label_columns = [col for col in df.columns if col not in ['number', 'title', 'state', 'created_at', 'description', 'is_cup']]
        active_labels = [col for col in label_columns if row.get(col) == True or row.get(col) == 1 or row.get(col) == 'TRUE']
        labels_text = ', '.join(active_labels) if active_labels else 'no labels'
        
        # Get issue number if available
        issue_number = row.get('number', idx)
        
        result = rank_single_issue(title, description, labels_text, idx, total)
        
        # Store minimal data - we'll only output ranking and score
        # But keep issue_number temporarily for display
        result['_issue_number'] = issue_number
        result['_title'] = title
        result['_original_index'] = idx
        
        results.append(result)
        
        # Calculate progress and ETA
        elapsed = time.time() - start_time
        if idx > 0:
            avg_time_per_issue = elapsed / (idx + 1)
            remaining = total - (idx + 1)
            eta_seconds = avg_time_per_issue * remaining
            eta_minutes = eta_seconds / 60
            progress_pct = ((idx + 1) / total) * 100
            print(f"[{idx + 1}/{total}] ({progress_pct:.1f}%) Score: {result['score']:.2f} | ETA: ~{eta_minutes:.1f}m | {title[:60]}...")
        else:
            print(f"[{idx + 1}/{total}] Score: {result['score']:.2f} | {title[:60]}...")
        
        # Respect rate limits (only if not the last item)
        if idx < total - 1:
            time.sleep(delay)
    
    # Create results dataframe
    results_df = pd.DataFrame(results)
    
    # Sort by score (descending)
    results_df = results_df.sort_values('score', ascending=False).reset_index(drop=True)
    
    # Add ranking (1-based)
    results_df['ranking'] = range(1, len(results_df) + 1)
    
    # Store metadata for display before removing
    display_data = {
        'issue_numbers': results_df['_issue_number'].tolist(),
        'titles': results_df['_title'].tolist()
    }
    
    # Rename _issue_number to issue_number for final output
    results_df['issue_number'] = results_df['_issue_number']
    
    # Keep ranking, score, and issue_number columns for final output (need issue_number for comparison)
    final_columns = ['ranking', 'score', 'issue_number']
    results_df = results_df[final_columns]
    
    # Store display data for later use (using a different method to avoid pandas warning)
    results_df.attrs['_display_data'] = display_data
    
    return results_df


def main():
    parser = argparse.ArgumentParser(
        description="Rank issues using GPT-4o based on title and description"
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Input CSV file containing issues with 'title' and 'description' columns"
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output CSV file with ranked issues (default: auto-generated with timestamp)"
    )
    parser.add_argument(
        "--run-id",
        "-r",
        type=int,
        default=None,
        help="Optional run ID to append to filename (e.g., --run-id 1 creates ranked_issues_run1.csv)"
    )
    parser.add_argument(
        "--delay",
        "-d",
        type=float,
        default=1.2,
        help="Delay between API calls in seconds (default: 1.2)"
    )
    parser.add_argument(
        "--limit",
        "-l",
        type=int,
        default=None,
        help="Limit the number of issues to rank (for testing)"
    )
    parser.add_argument(
        "--together",
        "-t",
        action="store_true",
        help="Rank all issues together in one API call (faster, reduces clustering)"
    )
    
    args = parser.parse_args()
    
    # Generate output filename if not provided
    if args.output is None:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if args.run_id is not None:
            args.output = f"ranked_issues_together_run{args.run_id}_{timestamp}.csv"
        else:
            args.output = f"ranked_issues_together_{timestamp}.csv"
    elif args.run_id is not None:
        # If output is provided but run_id is also provided, append run_id
        import os
        base, ext = os.path.splitext(args.output)
        args.output = f"{base}_run{args.run_id}{ext}"
    
    # Load CSV file
    print(f"Loading issues from: {args.input}")
    try:
        df = pd.read_csv(args.input)
    except Exception as e:
        print(f"Error loading CSV file: {e}")
        sys.exit(1)
    
    # Check required columns
    required_columns = ['title', 'description']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"Error: Missing required columns: {missing_columns}")
        print(f"Available columns: {list(df.columns)}")
        sys.exit(1)
    
    # Limit if specified
    if args.limit:
        df = df.head(args.limit)
        print(f"Limited to first {args.limit} issues for testing")
    
    print(f"Found {len(df)} issues to rank")
    print()
    
    # Rank issues
    if args.together:
        try:
            ranked_df = rank_all_issues_together(df)
        except Exception as e:
            print(f"\n❌ Failed to rank all issues together: {e}")
            print("Falling back to individual scoring...")
            ranked_df = rank_issues_batch(df, delay=args.delay)
    else:
        ranked_df = rank_issues_batch(df, delay=args.delay)
    
    # Save results
    ranked_df.to_csv(args.output, index=False)
    print()
    print("=" * 80)
    print(f"✅ Ranking complete!")
    print(f"📊 Results saved to: {args.output}")
    print(f"📈 Top 5 issues by CUP score:")
    print()
    
    # Display top 5 using stored metadata
    if hasattr(ranked_df, 'attrs') and '_display_data' in ranked_df.attrs:
        display_data = ranked_df.attrs['_display_data']
        for i in range(min(5, len(ranked_df))):
            row = ranked_df.iloc[i]
            issue_num = display_data['issue_numbers'][i]
            title = display_data['titles'][i]
            print(f"  {row['ranking']}. Score: {row['score']:.2f} - Issue #{issue_num} - {title[:70]}")
    else:
        for idx, row in ranked_df.head(5).iterrows():
            print(f"  {row['ranking']}. Score: {row['score']:.2f}")
    print()


if __name__ == "__main__":
    main()

