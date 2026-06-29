import time

from system.servers.server_base import Server
from system.clients.client_physalign import ClientPhysAlign


class PhysAlign(Server):
    def __init__(self, args, logger, save_path, resume_path=None):
        super().__init__(args, logger, save_path)
        self.set_clients(ClientPhysAlign)
        print(f"Total clients: {self.num_clients}")
        print("Server and clients ready.")

    def train(self):
        for round_num in range(self.global_rounds + 1):
            t_start = time.time()

            self.send_models()

            if round_num > 0:
                self.logger.info(f"\n--- Round {round_num} ---")
                self.evaluate()

            for client in self.clients:
                self.logger.info(f"Training client {client.id}")
                client.train(round_num)

            self.receive_models()
            self.aggregate_parameters()
            self.save_global_model(round_num)

            elapsed = time.time() - t_start
            print(f"Round {round_num} done in {elapsed:.1f}s")
