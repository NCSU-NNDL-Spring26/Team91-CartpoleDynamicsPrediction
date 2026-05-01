
import csv
import numpy as np
from dm_control import suite


def make_env(seed=0, task="balance"):
    """
    Create the dm_control cartpole environment.
    """
    env = suite.load(
        domain_name="cartpole",
        task_name=task,
        task_kwargs={"random": seed},
    )
    return env


def sample_random_action(action_spec, rng):
    """
    Sample a random control input uniformly within the actuator bounds.
    """
    return rng.uniform(
        low=action_spec.minimum,
        high=action_spec.maximum,
        size=action_spec.shape
    ).astype(action_spec.dtype)


def generate_cartpole_dataset(
    output_csv="cartpole_random_data.csv",
    num_episodes=50,
    steps_per_episode=200,
    task="balance",
    seed=0,
):
    rng = np.random.default_rng(seed)
    env = make_env(seed=seed, task=task)

    action_spec = env.action_spec()

    # Inspect state dimensions once so we can build the CSV header.
    env.reset()
    qpos_dim = env.physics.data.qpos.shape[0]
    qvel_dim = env.physics.data.qvel.shape[0]
    ctrl_dim = action_spec.shape[0]

    header = ["episode", "step", "time"]
    header += [f"action_{i}" for i in range(ctrl_dim)]
    header += [f"qpos_{i}" for i in range(qpos_dim)]
    header += [f"qvel_{i}" for i in range(qvel_dim)]

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for ep in range(num_episodes):
            time_step = env.reset()

            for step in range(steps_per_episode):
                # Record current state BEFORE applying action
                qpos = env.physics.data.qpos.copy()
                qvel = env.physics.data.qvel.copy()
                sim_time = float(env.physics.data.time)

                action = sample_random_action(action_spec, rng)

                row = [ep, step, sim_time]
                row += action.tolist()
                row += qpos.tolist()
                row += qvel.tolist()
                writer.writerow(row)

                time_step = env.step(action)

                if time_step.last():
                    break

    print(f"Saved dataset to {output_csv}")


if __name__ == "__main__":
    generate_cartpole_dataset(
        output_csv="cartpole_random_data.csv",
        num_episodes=100,
        steps_per_episode=300,
        task="balance",
        seed=42,
    )