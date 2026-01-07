#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "requests>=2.31.0",
# ]
# ///
"""Propose GitHub issue labels using Ollama."""

import argparse
import json
import sys
from typing import Any

import requests

# ANSI color codes
class Colors:
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    BOLD = "\033[1m"
    RESET = "\033[0m"


def fetch_issue_comments(
    repo: str,
    issue_number: int,
    token: str | None = None,
    limit: int = 10
) -> list[str]:
    """Fetch comments from a GitHub issue.

    Args:
        repo: Repository in format "owner/name"
        issue_number: Issue number
        token: Optional GitHub personal access token
        limit: Maximum number of comments to fetch

    Returns:
        List of comment bodies
    """
    url = f"https://api.github.com/repos/{repo}/issues/{issue_number}/comments"
    params = {"per_page": limit}
    headers = {"Accept": "application/vnd.github+json"}

    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        response = requests.get(url, params=params, headers=headers, timeout=10)
        response.raise_for_status()
        comments = response.json()
        return [comment["body"] for comment in comments if comment.get("body")]
    except Exception:
        # Silently fail - comments are optional
        return []


def fetch_issues(repo: str, token: str | None = None) -> list[dict[str, Any]]:
    """Fetch open issues from a GitHub repository.

    Args:
        repo: Repository in format "owner/name"
        token: Optional GitHub personal access token

    Returns:
        List of issue dictionaries

    Raises:
        requests.HTTPError: If the API request fails
    """
    url = f"https://api.github.com/repos/{repo}/issues"
    params = {"state": "open", "per_page": 100}
    headers = {"Accept": "application/vnd.github+json"}

    if token:
        headers["Authorization"] = f"Bearer {token}"

    response = requests.get(url, params=params, headers=headers)
    response.raise_for_status()

    # Filter out pull requests (they also appear in issues endpoint)
    issues = [issue for issue in response.json() if "pull_request" not in issue]
    return issues


def fetch_available_models(ollama_url: str) -> list[str]:
    """Fetch available models from Ollama server.

    Args:
        ollama_url: Ollama server URL

    Returns:
        List of available model names

    Raises:
        requests.HTTPError: If the API request fails
    """
    # Ollama API endpoint for listing models
    url = f"{ollama_url}/api/tags"

    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        models_data = response.json()

        # Extract model names from the response
        models = [model["name"] for model in models_data.get("models", [])]
        return models
    except Exception as e:
        print(f"Warning: Could not fetch models from {ollama_url}: {e}", file=sys.stderr)
        return []


def should_ignore_label(label: str, ignore_patterns: list[str]) -> bool:
    """Check if a label should be ignored based on patterns.

    Args:
        label: Label name to check
        ignore_patterns: List of patterns to ignore (supports * wildcard)

    Returns:
        True if label should be ignored
    """
    for pattern in ignore_patterns:
        if pattern.endswith("*"):
            # Prefix match
            if label.startswith(pattern[:-1]):
                return True
        elif pattern.startswith("*"):
            # Suffix match
            if label.endswith(pattern[1:]):
                return True
        else:
            # Exact match
            if label == pattern:
                return True
    return False


def apply_labels_to_issue(
    repo: str,
    issue_number: int,
    labels_to_add: list[str],
    token: str | None = None,
) -> bool:
    """Apply labels to a GitHub issue.

    Args:
        repo: Repository in format "owner/name"
        issue_number: Issue number
        labels_to_add: List of label names to add
        token: GitHub personal access token

    Returns:
        True if successful, False otherwise
    """
    if not token:
        print(f"  {Colors.RED}Error: GitHub token required to apply labels{Colors.RESET}")
        return False

    url = f"https://api.github.com/repos/{repo}/issues/{issue_number}/labels"
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
    }

    try:
        response = requests.post(url, json={"labels": labels_to_add}, headers=headers)
        response.raise_for_status()
        return True
    except requests.HTTPError as e:
        print(f"  {Colors.RED}Failed to apply labels: {e}{Colors.RESET}")

        if e.response.status_code == 403:
            print(f"  {Colors.YELLOW}403 Forbidden - Possible causes:{Colors.RESET}")
            print(f"    - Token missing 'repo' or 'public_repo' scope")
            print(f"    - No write access to {repo}")
            print(f"    - Check token at: https://github.com/settings/tokens")
        elif e.response.status_code == 401:
            print(f"  {Colors.YELLOW}401 Unauthorized - Token is invalid or expired{Colors.RESET}")

        return False


def fetch_labels(repo: str, token: str | None = None) -> list[str]:
    """Fetch all labels from a GitHub repository.

    Args:
        repo: Repository in format "owner/name"
        token: Optional GitHub personal access token

    Returns:
        List of label names

    Raises:
        requests.HTTPError: If the API request fails
    """
    url = f"https://api.github.com/repos/{repo}/labels"
    params = {"per_page": 100}
    headers = {"Accept": "application/vnd.github+json"}

    if token:
        headers["Authorization"] = f"Bearer {token}"

    response = requests.get(url, params=params, headers=headers)
    response.raise_for_status()

    return [label["name"] for label in response.json()]


def propose_labels_for_issue(
    issue: dict[str, Any],
    available_labels: list[str],
    model_name: str = "phi3.5:3.8b",
    ollama_url: str = "https://llm.sbr.pm",
    confidence_threshold: int = 75,
    existing_label_boost: int = 20,
    comments: list[str] | None = None,
) -> tuple[list[str], list[tuple[str, int]]]:
    """Use Ollama to propose labels for an issue with confidence scores.

    Args:
        issue: GitHub issue dictionary
        available_labels: List of available label names
        model_name: Ollama model to use
        ollama_url: Ollama server URL
        confidence_threshold: Minimum confidence (0-100) to accept a label
        existing_label_boost: Confidence boost for labels already on the issue
        comments: Optional list of issue comments to include in analysis

    Returns:
        Tuple of (accepted_labels, all_proposals_with_confidence)
        where all_proposals_with_confidence is a list of (label, confidence) tuples
    """
    # Build the prompt
    issue_title = issue["title"]
    issue_body = issue.get("body", "") or ""
    current_labels = [label["name"] for label in issue.get("labels", [])]
    current_labels_set = set(current_labels)

    # Build comments section if available
    comments_text = ""
    if comments:
        comments_summary = "\n".join([f"- {comment[:200]}" for comment in comments[:5]])
        comments_text = f"\nRecent Comments:\n{comments_summary}\n"

    prompt = f"""Given the following GitHub issue, suggest appropriate labels from the available labels list with confidence scores.

Issue Title: {issue_title}

Issue Body:
{issue_body[:500]}
{comments_text}
Current Labels: {", ".join(current_labels) if current_labels else "None"}

Available Labels:
{", ".join(available_labels)}

Please respond with labels and their confidence scores (0-100) in this exact format, one per line:
label_name: confidence_score

Example:
kind/bug: 85
area/api: 70
priority/high: 45

Only suggest labels from the available labels list above. Do not include any other text or explanation."""

    # Call Ollama API directly
    api_url = f"{ollama_url}/api/generate"
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(api_url, json=payload, timeout=180)
    response.raise_for_status()

    # Parse the response
    result = response.json()
    response_text = result.get("response", "").strip()

    # Parse label: confidence pairs
    all_proposals: list[tuple[str, int]] = []
    for line in response_text.split("\n"):
        line = line.strip()
        if ":" in line:
            parts = line.split(":", 1)
            label = parts[0].strip()
            try:
                confidence = int(parts[1].strip().rstrip("%"))
                # Only include valid labels from the available list
                if label in available_labels:
                    # Apply confidence boost for existing labels
                    if label in current_labels_set:
                        original_confidence = confidence
                        confidence = min(100, confidence + existing_label_boost)
                    all_proposals.append((label, confidence))
            except (ValueError, IndexError):
                continue

    # Filter to labels above threshold
    accepted = [label for label, conf in all_proposals if conf >= confidence_threshold]

    return accepted, all_proposals


def main() -> None:
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Propose labels for GitHub issues using Ollama"
    )
    parser.add_argument(
        "repo",
        help="GitHub repository in format owner/name (e.g., tektoncd/pipeline)"
    )
    parser.add_argument(
        "--github-token",
        help="GitHub personal access token (or set GITHUB_TOKEN env var)",
        default=None
    )
    parser.add_argument(
        "--model",
        default="phi3.5:3.8b",
        help="Ollama model name (default: phi3.5:3.8b, fast). Use llama3.1:8b for better quality."
    )
    parser.add_argument(
        "--models",
        help="Comma-separated list of models to use for consensus (e.g., 'phi3.5:3.8b,llama3.1:8b')"
    )
    parser.add_argument(
        "--no-comments",
        action="store_true",
        help="Exclude issue comments from the analysis (comments included by default)"
    )
    parser.add_argument(
        "--ollama-url",
        default="https://llm.sbr.pm",
        help="Ollama server URL (default: https://llm.sbr.pm)"
    )
    parser.add_argument(
        "--issue-number",
        type=int,
        help="Process only a specific issue number"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Limit number of issues to process (default: 5)"
    )
    parser.add_argument(
        "--unlabeled",
        action="store_true",
        help="Only process issues with no labels at all"
    )
    parser.add_argument(
        "--needs-triage",
        action="store_true",
        help="Only process issues without area/ or kind/ labels"
    )
    parser.add_argument(
        "--confidence",
        type=int,
        default=75,
        help="Minimum confidence threshold 0-100 to accept a label (default: 75)"
    )
    parser.add_argument(
        "--ignore-labels",
        default="priority/*,needs-ok-to-test,release-note*,approved,lgtm,size/*,cla*,lifecycle/*,do-not-merge/*",
        help="Comma-separated patterns of labels to ignore (supports * wildcard)"
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually apply the suggested labels to issues (requires --github-token)"
    )
    parser.add_argument(
        "--existing-boost",
        type=int,
        default=20,
        help="Confidence boost (0-100) for labels already on the issue (default: 20)"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show verbose output (available labels, etc.)"
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available models from Ollama server and exit"
    )

    args = parser.parse_args()

    # Handle --list-models
    if args.list_models:
        print(f"Fetching available models from {args.ollama_url}...")
        models = fetch_available_models(args.ollama_url)
        if models:
            print(f"\nAvailable models ({len(models)}):")
            for model in models:
                print(f"  - {model}")
        else:
            print("No models found or could not connect to server")
        sys.exit(0)

    try:
        # Parse ignore patterns
        ignore_patterns = [p.strip() for p in args.ignore_labels.split(",") if p.strip()]

        # Fetch labels
        print(f"Fetching labels from {args.repo}...")
        all_labels = fetch_labels(args.repo, args.github_token)

        # Filter out ignored labels
        labels = [label for label in all_labels if not should_ignore_label(label, ignore_patterns)]

        ignored_count = len(all_labels) - len(labels)
        print(f"Found {len(all_labels)} labels ({ignored_count} ignored, {len(labels)} available for suggestions)")

        # Show available labels in verbose mode
        if args.verbose:
            print(f"\n{Colors.BOLD}Available labels for suggestions:{Colors.RESET}")
            # Group labels by prefix (area/, kind/, etc.)
            label_groups: dict[str, list[str]] = {}
            for label in sorted(labels):
                if "/" in label:
                    prefix = label.split("/", 1)[0]
                    if prefix not in label_groups:
                        label_groups[prefix] = []
                    label_groups[prefix].append(label)
                else:
                    if "other" not in label_groups:
                        label_groups["other"] = []
                    label_groups["other"].append(label)

            # Display grouped labels
            for prefix in sorted(label_groups.keys()):
                group_labels = label_groups[prefix]
                print(f"  {Colors.BLUE}{prefix}/{Colors.RESET} ({len(group_labels)}): {', '.join(group_labels)}")
            print()

        # Fetch issues
        print(f"\nFetching issues from {args.repo}...")
        issues = fetch_issues(args.repo, args.github_token)

        # Filter to specific issue if requested
        if args.issue_number:
            issues = [issue for issue in issues if issue["number"] == args.issue_number]
            if not issues:
                print(f"Issue #{args.issue_number} not found")
                sys.exit(1)
        else:
            # Filter by labeling state
            if args.unlabeled:
                issues = [issue for issue in issues if len(issue.get("labels", [])) == 0]
                print(f"Filtered to {len(issues)} unlabeled issues")
            elif args.needs_triage:
                def needs_triage(issue: dict[str, Any]) -> bool:
                    labels = [label["name"] for label in issue.get("labels", [])]
                    # Check if missing area/ or kind/ labels
                    has_area = any(label.startswith("area/") for label in labels)
                    has_kind = any(label.startswith("kind/") for label in labels)
                    return not (has_area and has_kind)

                original_count = len(issues)
                issues = [issue for issue in issues if needs_triage(issue)]
                print(f"Filtered to {len(issues)} issues needing triage (missing area/ or kind/ labels)")

            # Limit number of issues
            issues = issues[:args.limit]

        # Determine which models to use
        models_to_use = []
        if args.models:
            models_to_use = [m.strip() for m in args.models.split(",")]
        else:
            models_to_use = [args.model]

        if len(models_to_use) > 1:
            print(f"Using multi-model consensus with: {', '.join(models_to_use)}\n")

        print(f"Processing {len(issues)} issue(s)...\n")

        # Process each issue
        for issue in issues:
            issue_num = issue["number"]
            issue_title = issue["title"]
            current_labels = [label["name"] for label in issue.get("labels", [])]

            print(f"Issue #{issue_num}: {issue_title}")
            print(f"  URL: https://github.com/{args.repo}/issues/{issue_num}")
            print(f"  Current labels: {', '.join(current_labels) if current_labels else 'None'}")

            # Fetch comments by default (unless --no-comments)
            comments = None
            if not args.no_comments:
                comments = fetch_issue_comments(args.repo, issue_num, args.github_token)
                if comments:
                    print(f"  Fetched {len(comments)} comment(s) for analysis")

            # Get proposals from each model
            if len(models_to_use) == 1:
                # Single model mode
                print(f"  Asking {models_to_use[0]} for label suggestions...")
                accepted, all_proposals = propose_labels_for_issue(
                    issue,
                    labels,
                    model_name=models_to_use[0],
                    ollama_url=args.ollama_url,
                    confidence_threshold=args.confidence,
                    existing_label_boost=args.existing_boost,
                    comments=comments
                )
            else:
                # Multi-model consensus mode
                print(f"  Asking {len(models_to_use)} models for consensus...")
                all_model_proposals: dict[str, dict[str, int]] = {}

                for model in models_to_use:
                    print(f"    - Querying {model}...")
                    _, model_proposals = propose_labels_for_issue(
                        issue,
                        labels,
                        model_name=model,
                        ollama_url=args.ollama_url,
                        confidence_threshold=args.confidence,
                        existing_label_boost=args.existing_boost,
                        comments=comments
                    )
                    all_model_proposals[model] = {label: conf for label, conf in model_proposals}

                # Compute consensus: average confidence across models
                label_scores: dict[str, list[int]] = {}
                for model, proposals in all_model_proposals.items():
                    for label, confidence in proposals.items():
                        if label not in label_scores:
                            label_scores[label] = []
                        label_scores[label].append(confidence)

                # Average scores and create proposals
                all_proposals = [
                    (label, int(sum(scores) / len(scores)))
                    for label, scores in label_scores.items()
                ]
                all_proposals.sort(key=lambda x: x[1], reverse=True)

                accepted = [label for label, conf in all_proposals if conf >= args.confidence]

                if args.verbose:
                    print(f"  Model consensus breakdown:")
                    for label, _ in all_proposals[:10]:  # Show top 10
                        scores_str = ", ".join([f"{model.split(':')[0]}: {all_model_proposals[model].get(label, 0)}%"
                                               for model in models_to_use])
                        print(f"    {label}: {scores_str}")

            # Display all proposals with confidence
            if all_proposals:
                print(f"  All suggestions:")
                for label, confidence in sorted(all_proposals, key=lambda x: x[1], reverse=True):
                    is_existing = label in current_labels
                    is_accepted = confidence >= args.confidence

                    if is_accepted:
                        status = f"{Colors.GREEN}✓{Colors.RESET}"
                        conf_color = Colors.GREEN
                        # Bold for new labels that will be added
                        if not is_existing:
                            label_display = f"{Colors.BOLD}{Colors.GREEN}{label}{Colors.RESET}"
                        else:
                            label_display = label
                    elif confidence >= 50:
                        status = f"{Colors.YELLOW}○{Colors.RESET}"
                        conf_color = Colors.YELLOW
                        label_display = label
                    else:
                        status = f"{Colors.RED}✗{Colors.RESET}"
                        conf_color = Colors.RED
                        label_display = label

                    # Mark labels that already exist on the issue
                    existing_marker = f" {Colors.BLUE}(existing +{args.existing_boost}){Colors.RESET}" if is_existing else ""
                    print(f"    {status} {label_display}: {conf_color}{confidence}%{Colors.RESET}{existing_marker}")
            else:
                print(f"  No suggestions")

            # Display accepted labels
            if accepted:
                # Separate new and existing labels
                new_labels = [label for label in accepted if label not in current_labels]
                existing_accepted = [label for label in accepted if label in current_labels]

                # Build display string
                display_parts = []
                if new_labels:
                    display_parts.append(f"{Colors.BOLD}{Colors.GREEN}{', '.join(new_labels)}{Colors.RESET}")
                if existing_accepted:
                    display_parts.append(f"{Colors.GREEN}{', '.join(existing_accepted)}{Colors.RESET}")

                print(f"  {Colors.BOLD}Accepted labels (≥{args.confidence}%):{Colors.RESET} {', '.join(display_parts)}")

                # Apply labels if requested
                if args.apply:
                    if new_labels:
                        print(f"  {Colors.BLUE}Applying new labels: {', '.join(new_labels)}{Colors.RESET}")
                        if apply_labels_to_issue(args.repo, issue_num, new_labels, args.github_token):
                            print(f"  {Colors.GREEN}✓ Labels applied successfully{Colors.RESET}")
                        else:
                            print(f"  {Colors.RED}✗ Failed to apply labels{Colors.RESET}")
                    else:
                        print(f"  All accepted labels already present on issue")
            else:
                print(f"  No labels above {args.confidence}% confidence threshold")
            print()

    except requests.HTTPError as e:
        print(f"GitHub API error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        error_msg = str(e)
        print(f"Error: {error_msg}", file=sys.stderr)

        # If it's an unknown model error, show available models
        if "unknown model" in error_msg.lower():
            print("\nFetching available models from Ollama server...", file=sys.stderr)
            models = fetch_available_models(args.ollama_url)
            if models:
                print(f"\nAvailable models:", file=sys.stderr)
                for model in models:
                    print(f"  - {model}", file=sys.stderr)
                print(f"\nUse --model <name> to specify a model", file=sys.stderr)

        sys.exit(1)


if __name__ == "__main__":
    main()
