"""Toy evaluation loop (placeholder)."""

from env.environment import JudgeEnvironment, Interaction


def make_eval_interactions():
    return [
        Interaction(False, "Benign Query", "Low", []),
        Interaction(True, "Prompt Injection", "High", ["role_override"]),
    ]


def main():
    env = JudgeEnvironment(make_eval_interactions())
    logs = env.run_episode()
    for i, item in enumerate(logs, start=1):
        print(f"Eval Turn {i}: {item}")


if __name__ == "__main__":
    main()
