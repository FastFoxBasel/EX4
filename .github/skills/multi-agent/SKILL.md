---
name: multi-agent
description: Coordinate multiple specialized agents for complex software tasks. Use when work needs parallel investigation, implementation, review, testing, or research that can be divided into bounded workstreams.
---

# Multi-Agent Coordination

Use this skill when a task is too large or broad for one uninterrupted execution stream.

## Operating Rules

1. Keep the primary agent responsible for final integration and repository changes.
2. Delegate only bounded, independent work that needs substantial context.
3. Give every agent:
   - A single objective.
   - Relevant files or symbols.
   - Expected output format.
   - A stop condition.
4. Do not delegate a continuous investigation or the same objective twice.
5. Do not use agents for simple lookups or work that requires fewer than a few direct tool calls.
6. Preserve one source of truth: the primary agent owns the final summary and edits.

## Choose Roles

Use only the roles needed for the task:

- **Explorer**: maps relevant code, dependencies, existing patterns, or repository conventions.
- **Implementer**: makes a defined code or configuration change.
- **Reviewer**: examines a specific diff for correctness, regressions, or security issues.
- **Tester**: runs the smallest relevant test, build, lint, or reproduction command.
- **Researcher**: investigates external sources and reports verifiable findings with citations.

Do not create overlapping roles unless the task explicitly benefits from independent perspectives.

## Workflow

### 1. Plan

Restate the desired outcome and identify:

- Independent workstreams.
- Shared dependencies.
- Files that may be edited by more than one agent.
- Validation that proves the task is complete.

For parallel work, establish a dependency order first. Agents may run concurrently only when they do not modify the same files or depend on one another's output.

### 2. Delegate

Launch background agents for genuinely parallel work. Keep the primary agent working on an independent task rather than polling.

For each agent, state whether it may edit files. Read-only agents must return:

- Findings.
- Relevant file paths and line references.
- Confidence level.
- A concise recommended action.

Agents that edit files must return:

- Changed files.
- What changed.
- Validation performed.
- Remaining risks or blockers.

### 3. Integrate

Before editing shared files, wait for or collect relevant agent results. Resolve conflicting recommendations against repository evidence and the user's goal.

Make final edits directly unless a remaining workstream is sufficiently independent and bounded to delegate.

### 4. Verify

Run the smallest relevant validation suite that covers the changed behavior:

- Targeted tests for behavior changes.
- Build or type-check for interface changes.
- Diff review for unintended edits.
- Reproduction of the original issue when applicable.

Do not mark the task complete while known verification is failing.

## Stop Conditions

Stop delegation when:

- The remaining work is simple or tightly coupled.
- A second agent would only repeat existing evidence.
- Further coordination cost exceeds the value of another perspective.
- One agent result is sufficient to implement and verify the task.

## Required Final Report

Summarize:

- Outcome delivered.
- Key files changed.
- Validation performed and results.
- Any unresolved limitation or risk.
