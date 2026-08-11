# GitHub Collaboration Guide

To seamlessly collaborate, the repository must be hosted on GitHub and properly configured for dual-access.

## 1. Setting Up the Repository (For the Repository Owner)
If this repository is not yet pushed to GitHub:
1. Create a new, empty repository on GitHub (Private recommended).
2. Connect this local repository to GitHub:
   ```bash
   git remote add origin https://github.com/YourUsername/Synthetic_Silence.git
   git branch -M main
   git push -u origin main
   ```
3. Go to **Settings > Collaborators** on GitHub and invite your research partner.

## 2. Setting Up the Repository (For the Research Partner)
1. Accept the GitHub invitation in your email.
2. Follow the [Second Device Setup Guide](SECOND_DEVICE_SETUP.md) to clone the exact same repository directly.
3. *Do not "Fork" the repository.* Both researchers should work within the same shared repository using branches.

## 3. Core Terminology
- **Repository Owner**: The person whose GitHub account hosts the project.
- **Collaborator**: The partner who has write-access to the repository.
- **Branch**: A safe, isolated parallel version of the code where you experiment.
- **Pull Request (PR)**: A formal request on GitHub asking your partner to review and approve your branch before it joins the main code.
- **Merge**: The act of combining an approved branch into `main`.
