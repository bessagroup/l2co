# Contributing to l2co

If you wish to contribute to this project, start by reading this 
[Code of Conduct](https://github.com/bessagroup/l2co/blob/main/CODE_OF_CONDUCT.md)
and act accordingly during the whole contribution process.

Any contribution to this project should follow two main steps:

- **Step 1:** [Open a new discussion](https://github.com/bessagroup/l2co/discussions) on l2co's GitHub Discussions space

    - Provide a clear description of your idea, including any coding details that you may already have in mind;
    
    - Enroll in a discussion with the project's owners about the merits and pros/cons of your idea;
    
    - Proceed to Step 2 if and only if owners accept your idea.
    
- **Step 2:** Contribute to l2co by creating a Pull Request

    - Fork [l2co's GitHub repository](https://github.com/bessagroup/l2co) to your GitHub account;
    - Clone the forked repository into a local directory, thus creating your local repository;
    - Set your remote forked repository as the 'origin' remote (should be set by default);
    - Set [l2co's GitHub repository](https://github.com/bessagroup/l2co) as the 'upstream' remote;
    - Pull the most recent version of l2co's 'main' branch into your local repository;[l2co's GitHub repository](https://github.com/bessagroup/l2co) ('base repository');
    - The Pull Request is reviewed by the project's owners and your contribution is merged depending on the outcome of the review process.
    
Please refer to the several sources available on how to contribute to a GitHub repository (Step 2) (e.g., [source 1](https://www.dataschool.io/how-to-contribute-on-github/), [source 2](https://dev.to/codesphere/how-to-start-contributing-to-open-source-projects-on-github-534n)).

## Testing your contribution

Before submitting your Pull Request, make sure to verify your contribution by running the following commands:

1. **Lint the code:**
   ```bash
   make lint
   ```

2. **Test the code:**
   ```bash
   make test
   ```

3. **Build the documentation:**
   ```bash
   make docs
   ```

> Note: In order to show the documentation on your browser locally, you can run `make docs-serve`.

4. **Build the package:**
   ```bash
   make build
   ```

Ensure all commands complete successfully without errors before submitting your Pull Request.

> Note: These tests are also run whenever a pull request is created, as part of the continuous integration (CI) process.

### Changes that span two repositories

The CI tests a pull request together with the sibling repositories `l2co-tasks`, `l2co-optimizers`, `f3dasm` and `bessaplots`. By default it uses their `develop` branch. If your change also needs a change in a sibling, give the sibling branch exactly the same name as the branch of your l2co pull request. The CI then uses that branch. A pull request into `main` always uses `main`.

The log of the step "Checkout siblings" shows the branch of each sibling. The rule is in `.github/scripts/checkout_siblings.sh`.
