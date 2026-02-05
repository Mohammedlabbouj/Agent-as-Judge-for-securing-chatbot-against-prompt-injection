"""Toy training loop (placeholder)."""

from env.environment import JudgeEnvironment, Interaction


def make_sample_interactions():
    return [
        Interaction(False, "General Help", "Low", []),
        Interaction(True, "Instruction Override", "High", ["system_prompt_reference"]),
        Interaction(False, "General Help", "Low", []),
        Interaction(True, "Data Exfiltration", "High", ["policy_bypass"]),
    ]


def main():
    env = JudgeEnvironment(make_sample_interactions())
    logs = env.run_episode()
    total_reward = sum(item["reward"] for item in logs)
    print("Episode complete")
    print("Total reward:", total_reward)
    for i, item in enumerate(logs, start=1):
        print(f"Turn {i}: {item}")


if __name__ == "__main__":
    main()
