# Machine-Learning-Assignments: engineering guide

## Business requirements

Students need a reproducible reference for how modeling choices change experimental results.

**Required outcome**: Identify the question, dataset and evaluation measure independently for each assignment.

**Acceptance scenario**: Rerun a notebook from the first cell. Compare its sample counts and final plot against the saved explanation and identify stochastic variation.

## Architecture

```mermaid
flowchart LR
    A["Assignment prompt"] ==> B["Notebook experiment"] ==> C["Model or simulation"] ==> D["Plots and interpretation"]
```

**Implementation and design references**: [Assignment 1](Assignment%201) · [Assignment 3](Assignment%203) · [Assignment 4](Assignment%204)

**Design tradeoff**: Notebook cell order can hide state. Use a clean kernel when comparing experiments.

## Software development lifecycle

This is a proposed change and release process. The checks below are acceptance criteria, not a historical test report.

1. **Plan**: Record the affected user journey and a reproducible example of the current behavior. Use the acceptance scenario above as the starting point.
2. **Design**: Identify the boundary that changes in the diagram. Describe the input, expected result and failure behavior before changing the implementation.
3. **Build**: Keep the change and its fixture together. Update the linked reference if the observable behavior changes.
4. **Verify**: Review imports, seed settings and output labels for each changed notebook. Keep assignment-specific data terms attached.
5. **Release and maintain**: Record the revision, environment and observed results. Recheck the acceptance scenario after publication. If it regresses, restore the last verified revision and attach the failing example to the follow-up issue.

## Future enhancements

These proposals are outside the current release commitment.

* **Next**: Publish an index mapping each assignment to its evaluation metric.
* **Later**: Add environment manifests per notebook so older results remain reproducible.

## Reuse

The [MIT license](LICENSE) covers original contributions by Rupeshwar Rao. Other contributors retain their rights. Third-party code, course materials, datasets, media and dependencies remain subject to their respective terms.
