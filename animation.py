import csv
import numpy as np
from dm_control import suite
from dm_control import viewer


class RandomCartpoleLogger:
    def __init__(self, env, output_csv="cartpole_viewer_data.csv", seed=0):
        self.env = env
        self.rng = np.random.default_rng(seed)
        self.action_spec = env.action_spec()
        self.output_csv = output_csv

        self.episode = 0
        self.step = 0

        qpos_dim = env.physics.data.qpos.shape[0]
        qvel_dim = env.physics.data.qvel.shape[0]
        ctrl_dim = self.action_spec.shape[0]

        self.file = open(self.output_csv, "w", newline="")
        self.writer = csv.writer(self.file)

        header = ["episode", "step", "time"]
        header += [f"action_{i}" for i in range(ctrl_dim)]
        header += [f"qpos_{i}" for i in range(qpos_dim)]
        header += [f"qvel_{i}" for i in range(qvel_dim)]
        self.writer.writerow(header)

        self.last_step_type = None

    def sample_random_action(self):
        return self.rng.uniform(
            low=self.action_spec.minimum,
            high=self.action_spec.maximum,
            size=self.action_spec.shape,
        ).astype(self.action_spec.dtype)

    def policy(self, time_step):
        """
        Called by the viewer every simulation step.
        We log the current state, then return a random action.
        """
        # Detect reset/new episode
        if time_step.first():
            if self.last_step_type is not None:
                self.episode += 1
            self.step = 0

        qpos = self.env.physics.data.qpos.copy()
        qvel = self.env.physics.data.qvel.copy()
        sim_time = float(self.env.physics.data.time)

        action = self.sample_random_action()

        row = [self.episode, self.step, sim_time]
        row += action.tolist()
        row += qpos.tolist()
        row += qvel.tolist()
        self.writer.writerow(row)
        self.file.flush()

        self.step += 1
        self.last_step_type = time_step.step_type

        return action

    def close(self):
        self.file.close()


def main():
    env = suite.load(
        domain_name="cartpole",
        task_name="balance",   # try "balance" or "swingup"
        task_kwargs={"random": 42},
    )

    logger = RandomCartpoleLogger(
        env,
        output_csv="cartpole_viewer_data.csv",
        seed=42,
    )

    try:
        viewer.launch(env, policy=logger.policy)
    finally:
        logger.close()
        print(f"Saved data to {logger.output_csv}")


if __name__ == "__main__":
    main()