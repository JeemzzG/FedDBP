import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from flcore.clients.clientdbp import clientDBP
from flcore.servers.serverbase import Server
from flcore.clients.clientbase import load_item, save_item

from collections import defaultdict
from torch.utils.data import DataLoader
import numpy as np
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional


class FedDBP(Server):
    def __init__(self, args, times):
        super().__init__(args, times)

        # Select slow clients
        self.set_slow_clients()
        self.set_clients(clientDBP)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        self.Budget = []
        self.num_classes = args.num_classes
        self.feature_dim = args.feature_dim

        # Global prototypes: Shared by all clients
        self.global_prototypes = {}  # {class_id: torch.Tensor}

        # Local prototypes collection: Stores local prototypes for all clients
        self.client_local_prototypes = {}  # {client_id: {class_id: torch.Tensor}}

        self.CEloss = nn.CrossEntropyLoss()
        self.MSEloss = nn.MSELoss()

    def train(self):
        for i in range(self.global_rounds + 1):
            s_t = time.time()
            self.selected_clients = self.select_clients()

            if i % self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate heterogeneous models")
                self.evaluate()

            for client in self.selected_clients:
                client.train()

            self.aggregate_prototypes()

            self.Budget.append(time.time() - s_t)
            print('-' * 50, self.Budget[-1])

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        print(max(self.rs_test_acc))
        print(sum(self.Budget[1:]) / len(self.Budget[1:]))

        self.save_results()

    def aggregate_prototypes(self):
        """
        Aggregate prototypes from selected clients.
        """
        self.selected_clients = self.select_clients()

        # Initialize global prototype dictionary structure
        for client in self.selected_clients:
            if client.id not in self.global_prototypes:
                self.global_prototypes[client.id] = {}

        # Step 1: Collect local prototypes and channel importance scores
        client_prototypes = {}
        client_channel_importances = {}
        for client in self.selected_clients:
            client_id = client.id
            local_protos = load_item(f"Client_{client_id}", 'local_protos', self.save_folder_name)
            local_channel_importances = load_item(f"Client_{client_id}", 'channel_importance', self.save_folder_name)
            if local_protos:
                client_prototypes[client_id] = local_protos
                client_channel_importances[client_id] = local_channel_importances
                self.client_local_prototypes[client_id] = local_protos

        # Step 2: Update personalized global prototypes
        self._update_personalized_prototypes(client_prototypes, client_channel_importances)

        # Step 3: Save personalized global prototypes
        save_item(self.global_prototypes, self.role, 'global_protos', self.save_folder_name)

    def _update_personalized_prototypes(self, client_prototypes: Dict[int, Dict],
                                        client_channel_importances: Dict[int, Dict]):
        """
        Generate personalized global prototypes using a selective fusion mechanism based on Top-K channel importance.

        Key Concept:
        1. Sort channels by importance score.
        2. For Top-K (K=30) important channels: use Local Weight 1.0, Global Weight 0.
        3. For remaining channels: use global prototype (Global Weight 1.0).
        4. Create zero prototypes for classes missing across all clients.

        Args:
            client_prototypes: Dictionary of client prototypes {client_id: {class_id: prototype_tensor}}
            client_channel_importances: Dictionary of channel importance {client_id: {class_id: importance_tensor}}
        """

        # Hyperparameters
        K = 30  # Number of Top-K channels
        LOCAL_WEIGHT = 1.0  # Weight for local prototype in important channels
        GLOBAL_WEIGHT = 0  # Weight for global prototype in important channels

        # Compute global mean prototypes (for missing classes and fusion)
        global_mean_prototypes = self._compute_global_mean(client_prototypes)

        # Get all possible class IDs
        all_class_ids = list(range(self.num_classes))
        if not all_class_ids:
            print("Warning: No class prototypes available for aggregation.")
            return

        # Use predefined feature dimension
        prototype_dim = self.feature_dim

        # Statistics variables
        updated_clients = 0
        selective_fusion_count = 0
        direct_assigned_count = 0
        zero_prototype_count = 0

        # Generate personalized prototypes for each client
        for client in self.selected_clients:
            client_id = client.id
            client_updated = False

            for class_id in all_class_ids:
                try:
                    # Check if client has local prototype and importance info for this class
                    if (client_id in client_prototypes and
                            class_id in client_prototypes[client_id] and
                            client_id in client_channel_importances and
                            class_id in client_channel_importances[client_id]):

                        # ====== Selective Fusion based on Top-K Channel Importance ======

                        # Get local prototype and importance
                        local_proto = client_prototypes[client_id][class_id].to(self.device)
                        local_proto = F.normalize(local_proto, p=2, dim=0)

                        importance = client_channel_importances[client_id][class_id].to(self.device)

                        # Get global prototype
                        if class_id in global_mean_prototypes:
                            global_proto = global_mean_prototypes[class_id].to(self.device)
                            global_proto = F.normalize(global_proto, p=2, dim=0)
                        else:
                            # If global prototype does not exist, create zero prototype
                            global_proto = torch.zeros(prototype_dim).to(self.device)

                        # Step 1: Identify Top-K important channels
                        _, top_k_indices = torch.topk(importance, k=min(K, len(importance)), largest=True)

                        # Step 2: Create fusion weight mask (Optional for visualization, unused in calculation below)
                        # fusion_mask = torch.zeros_like(importance).to(self.device)
                        # fusion_mask[top_k_indices] = LOCAL_WEIGHT

                        # Step 3: Selective fusion
                        # Top-K channels: Local * 1.0 + Global * 0
                        # Remaining channels: Global * 1.0
                        personalized_prototype = torch.zeros_like(local_proto).to(self.device)

                        # Weighted fusion for Top-K channels
                        personalized_prototype[top_k_indices] = (
                                LOCAL_WEIGHT * local_proto[top_k_indices] +
                                GLOBAL_WEIGHT * global_proto[top_k_indices]
                        )

                        # Use global prototype directly for remaining channels
                        other_indices = torch.ones(len(importance), dtype=torch.bool).to(self.device)
                        other_indices[top_k_indices] = False
                        personalized_prototype[other_indices] = global_proto[other_indices]

                        # Step 4: Final normalization (only if prototype is not all zeros)
                        if torch.norm(personalized_prototype) > 0:
                            personalized_prototype = F.normalize(personalized_prototype, p=2, dim=0)

                        # Store personalized prototype
                        self.global_prototypes[client_id][class_id] = personalized_prototype
                        selective_fusion_count += 1

                    else:
                        # ====== Client does not have this class ======
                        if class_id in global_mean_prototypes:
                            # Use global mean prototype
                            self.global_prototypes[client_id][class_id] = global_mean_prototypes[class_id].to(
                                self.device)
                            direct_assigned_count += 1
                        else:
                            # Class missing in all clients, create zero prototype
                            zero_prototype = torch.zeros(prototype_dim).to(self.device)
                            self.global_prototypes[client_id][class_id] = zero_prototype
                            zero_prototype_count += 1

                    if not client_updated:
                        updated_clients += 1
                        client_updated = True

                except Exception as e:
                    print(f"Error processing client {client_id} class {class_id}: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    continue

    def _compute_global_mean(self, client_prototypes: Dict[int, Dict]):
        """
        Compute global mean prototypes across all classes, including zero-initialization for missing classes.

        Args:
            client_prototypes: Dictionary of client prototypes

        Returns:
            Dict: Global mean prototypes {class_id: mean_prototype}
        """
        if not client_prototypes:
            print("Warning: No client prototypes found. Creating zero prototypes for all classes.")
            global_mean_prototypes = {}
            for class_id in range(self.num_classes):
                zero_prototype = torch.zeros(self.feature_dim).to(self.device)
                global_mean_prototypes[class_id] = zero_prototype
            return global_mean_prototypes

        class_prototypes_list = defaultdict(list)

        # Collect prototypes of the same class from all clients
        for client_id, prototypes in client_prototypes.items():
            for class_id, prototype in prototypes.items():
                if prototype is not None:
                    class_prototypes_list[class_id].append(prototype)

        global_mean_prototypes = {}

        # Iterate over all possible class IDs
        all_class_ids = list(range(self.num_classes))

        for class_id in all_class_ids:
            if class_id in class_prototypes_list and class_prototypes_list[class_id]:
                # Classes with client data: Compute mean prototype
                prototype_list = class_prototypes_list[class_id]
                try:
                    prototype_list = [p.to(self.device) for p in prototype_list]
                    stacked = torch.stack(prototype_list, dim=0)
                    mean_proto = torch.mean(stacked, dim=0)

                    # Normalize only if mean prototype is not zero
                    if torch.norm(mean_proto) > 0:
                        global_mean_prototypes[class_id] = F.normalize(mean_proto, p=2, dim=0)
                    else:
                        global_mean_prototypes[class_id] = mean_proto
                except Exception as e:
                    print(f"Error computing global mean for class {class_id}: {str(e)}")
                    zero_prototype = torch.zeros(self.feature_dim).to(self.device)
                    global_mean_prototypes[class_id] = zero_prototype
                    continue
            else:
                # Classes missing in all clients: Create zero prototype
                zero_prototype = torch.zeros(self.feature_dim).to(self.device)
                global_mean_prototypes[class_id] = zero_prototype
                # print(f"Created zero prototype for class {class_id} (missing in all clients)")

        return global_mean_prototypes