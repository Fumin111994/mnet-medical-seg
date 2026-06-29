#!/bin/bash
# Push M-Net repository to GitHub
# Usage: ./push.sh

REPO_URL="https://github.com/Fumin111994/mnet-medical-seg.git"

echo "============================================"
echo "  M-Net GitHub Push Helper"
echo "============================================"
echo ""
echo "Repository: $REPO_URL"
echo ""

# Check if git is installed
if ! command -v git &> /dev/null; then
    echo "Error: git is not installed. Please install git first."
    echo "  Ubuntu/Debian: sudo apt install git"
    echo "  macOS: brew install git"
    exit 1
fi

# Check if this is the repo directory
if [ ! -d ".git" ]; then
    echo "Error: Not a git repository. Please run this script from the mnet_github_repo directory."
    exit 1
fi

echo "Step 1: Checking remote configuration..."
git remote -v

echo ""
echo "Step 2: Pushing to GitHub..."
echo ""
echo "You will be prompted for your GitHub credentials."
echo ""
echo "  Username: Fumin111994"
echo "  Password: Use your Personal Access Token (NOT your GitHub password)"
echo ""
echo "If you don't have a Personal Access Token:"
echo "  1. Go to https://github.com/settings/tokens"
echo "  2. Click 'Generate new token (classic)'"
echo "  3. Select 'repo' scope"
echo "  4. Generate and copy the token"
echo ""
read -p "Press Enter to continue..."

git push -u origin main

if [ $? -eq 0 ]; then
    echo ""
    echo "============================================"
    echo "  Successfully pushed to GitHub!"
    echo "  https://github.com/Fumin111994/mnet-medical-seg"
    echo "============================================"
else
    echo ""
    echo "Push failed. Common solutions:"
    echo "  1. If you see 'Support for password authentication was removed':"
    echo "     Use a Personal Access Token instead of password"
    echo "  2. If you see 'Repository not found':"
    echo "     Make sure the repository exists on GitHub and is empty"
    echo "  3. Try: git push -u origin main --force"
fi
