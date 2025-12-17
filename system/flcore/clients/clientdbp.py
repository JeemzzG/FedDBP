import copy
import torch
import torch.nn as nn
import numpy as np
import time
from flcore.clients.clientbase import Client, load_item, save_item

from collections import defaultdict, OrderedDict
import torch.nn.functional as F


class clientDBP(Client):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)
        torch.manual_seed(0)

        self.loss_mse = nn.MSELoss()
        self.last_round_acc = 0
        self.feature_dim = args.feature_dim

        self.temperature = args.temperature
        self.alpha = args.alpha
        self.delta = args.delta
        self.beta = args.beta
        self.gamma = args.gamma

        # Hyperparameters for loss components:
        # alpha: Shared branch classification loss
        # delta: Decision branch classification loss
        # beta: Shared branch MSE loss
        # gamma: Decision branch contrastive loss

        # Shared branch: 2-layer MLP
        self.shared_branch = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim),
            nn.ReLU(),
            nn.Linear(self.feature_dim, self.feature_dim)
        ).to(self.device)

        # Decision branch: 2-layer MLP
        self.dec_branch = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim),
            nn.ReLU(),
            nn.Linear(self.feature_dim, self.feature_dim)
        ).to(self.device)

    def train(self):
        trainloader = self.load_train_data()
        model = load_item(self.role, 'model', self.save_folder_name)
        global_protos_total = load_item('Server', 'global_protos', self.save_folder_name)
        if global_protos_total is not None:
            global_protos = global_protos_total[self.id]

        optimizer = torch.optim.SGD(
            list(model.parameters()) + list(self.shared_branch.parameters()) + list(self.dec_branch.parameters()),
            lr=self.learning_rate
        )

        model.train()
        self.shared_branch.train()
        self.dec_branch.train()

        start_time = time.time()
        max_local_epochs = self.local_epochs
        if self.train_slow:
            max_local_epochs = np.random.randint(1, max_local_epochs // 2)

        for step in range(max_local_epochs):
            for i, (x, y) in enumerate(trainloader):
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                if self.train_slow:
                    time.sleep(0.1 * np.abs(np.random.rand()))

                base_rep = model.base(x)

                # Forward pass through branches
                shared_rep = self.shared_branch(base_rep)
                dec_rep = self.dec_branch(base_rep)

                # Both branches pass through the shared classification head
                shared_output = model.head(shared_rep)
                dec_output = model.head(dec_rep)

                # === Calculate Losses ===
                # 1. Shared branch classification loss (primary constraint)
                loss_shared_ce = self.loss(shared_output, y)

                # 2. Decision branch classification loss (auxiliary constraint)
                loss_dec_ce = self.loss(dec_output, y)

                # 3. Shared MSE loss (direct alignment with semantic centers)
                loss_shared_mse = 0
                if global_protos_total is not None:
                    proto_new = copy.deepcopy(shared_rep.detach())
                    for j, yy in enumerate(y):
                        y_c = yy.item()
                        if type(global_protos[y_c]) != type([]):
                            proto_new[j, :] = global_protos[y_c].data
                    loss_shared_mse += self.loss_mse(proto_new, shared_rep)

                # 4. Decision contrastive loss (enhance discriminability)
                loss_dec_contrastive = 0
                if global_protos_total is not None:
                    proto_list = [proto.to(self.device) for proto in global_protos.values() if type(proto) != type([])]
                    if proto_list:
                        global_protos_tensor = torch.stack(proto_list)

                        # Feature normalization
                        dec_rep_norm = F.normalize(dec_rep, p=2, dim=1)
                        global_protos_norm = F.normalize(global_protos_tensor, p=2, dim=1)

                        # Calculate normalized Euclidean distance
                        distances = torch.cdist(dec_rep_norm, global_protos_norm, p=2)

                        # Calculate adaptive margin (based on L2 distance)
                        pos_dists = torch.gather(distances, 1, y.unsqueeze(1)).squeeze(1)
                        pos_dist_avg = pos_dists.mean()

                        # Calculate average negative distance (excluding positive samples)
                        neg_distances = distances.clone()
                        neg_distances.scatter_(1, y.unsqueeze(1), float('inf'))
                        valid_neg_distances = neg_distances[neg_distances != float('inf')]
                        neg_dist_avg = valid_neg_distances.mean()

                        adaptive_margin = (pos_dist_avg + neg_dist_avg) / 2

                        # === Original contrastive loss denominator ===
                        pos_dists_scaled = pos_dists / self.temperature
                        distances_scaled = distances / self.temperature

                        numerator = torch.exp(-pos_dists_scaled)
                        original_denominator = torch.sum(torch.exp(-distances_scaled), dim=1)

                        # === Added: Margin term Zi ===
                        # For L2 distance: max(0, margin - distance) - effective only for hard negatives within margin
                        margin_term = torch.clamp(adaptive_margin - distances, min=0)
                        # Exclude positive sample positions
                        margin_term.scatter_(1, y.unsqueeze(1), 0)
                        # Temperature scaling and summation
                        Zi = torch.sum(torch.exp(-margin_term / self.temperature), dim=1)

                        # === Final loss: Original denominator + Margin term ===
                        enhanced_denominator = original_denominator + Zi
                        loss_dec_contrastive = -torch.log(numerator / (enhanced_denominator + 1e-8)).mean()

                # Total loss: weighted combination of four components
                total_loss = (self.alpha * loss_shared_ce +
                              self.delta * loss_dec_ce +
                              self.beta * loss_shared_mse +
                              self.gamma * loss_dec_contrastive)

                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()

        save_item(model, self.role, 'model', self.save_folder_name)
        self.collect_protos()
        self.analyze_channel_importance()
        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.time() - start_time

    def collect_protos(self):
        """Collect features output by the shared branch as prototypes."""
        trainloader = self.load_train_data()
        model = load_item(self.role, 'model', self.save_folder_name)
        model.eval()
        self.shared_branch.eval()

        # Collect features by class
        class_features = defaultdict(list)

        with torch.no_grad():
            for x, y in trainloader:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)

                # Feature extraction: backbone -> shared branch
                base_rep = model.base(x)
                shared_rep = self.shared_branch(base_rep)

                # Group by class
                for i, label in enumerate(y):
                    class_features[label.item()].append(shared_rep[i].cpu())

        # Calculate prototypes for each class
        local_prototypes = {}
        for class_id, features in class_features.items():
            if features:
                # Calculate mean as prototype
                class_prototype = torch.stack(features).mean(dim=0)
                class_prototype = class_prototype.to(self.device)
                local_prototypes[class_id] = class_prototype

        # Save local prototypes
        save_item(local_prototypes, self.role, 'local_protos', self.save_folder_name)

    def analyze_channel_importance(self):
        """
        Analyze channel importance of the 512-dim feature vector (based on shared branch).
        """
        trainloader = self.load_train_data()
        model = load_item(self.role, 'model', self.save_folder_name)
        model.eval()
        self.shared_branch.eval()

        # Store Fisher information for each class
        class_fisher_info = defaultdict(list)

        # Do not use torch.no_grad() as gradients are required
        for batch_idx, (x, y) in enumerate(trainloader):
            # Process input data
            if type(x) == type([]):
                x[0] = x[0].to(self.device)
            else:
                x = x.to(self.device)
            y = y.to(self.device)

            batch_size = x.size(0) if not isinstance(x, list) else x[0].size(0)

            # Calculate for each sample individually
            for sample_idx in range(batch_size):
                # Get single sample
                if isinstance(x, list):
                    sample_x = x[0][sample_idx:sample_idx + 1]
                else:
                    sample_x = x[sample_idx:sample_idx + 1]
                sample_y = y[sample_idx:sample_idx + 1]

                # Ensure input requires gradient
                sample_x.requires_grad_(True)

                # Forward pass
                base_rep = model.base(sample_x)  # [1, 512]
                shared_rep = self.shared_branch(base_rep)  # [1, 512]
                shared_rep.retain_grad()  # Retain gradient for intermediate variable
                output = model.head(shared_rep)  # [1, num_classes]

                # Calculate log probabilities (for Fisher information)
                log_probs = F.log_softmax(output, dim=1)

                # Use log probability of ground truth
                target_class = sample_y[0]
                target_log_prob = log_probs[0, target_class]

                # Calculate gradient (w.r.t log probability)
                rep_grad = torch.autograd.grad(
                    outputs=target_log_prob,
                    inputs=shared_rep,
                    create_graph=False,  # Fisher does not need second-order derivatives
                    retain_graph=False,
                    only_inputs=True
                )[0]

                # Calculate Fisher information (squared gradients)
                # Fisher Info diagonal = E[∇log p(y|x,θ) · ∇log p(y|x,θ)^T]
                fisher_diagonal = rep_grad.pow(2).squeeze(0)  # [512]

                # Store result
                class_id = target_class.item()
                class_fisher_info[class_id].append(fisher_diagonal.cpu())

        # Calculate average Fisher information per class as channel importance
        channel_importance_scores = {}
        for class_id in class_fisher_info:
            # Calculate mean across all samples for the class
            class_fisher = torch.stack(class_fisher_info[class_id])
            avg_fisher = torch.mean(class_fisher, dim=0)

            # Square root of Fisher info as importance score
            # Square root converts second-order info back to first-order scale
            channel_importance_scores[class_id] = torch.sqrt(avg_fisher + 1e-8)

        # Save channel-level importance scores
        save_item(channel_importance_scores, self.role, 'channel_importance', self.save_folder_name)

    def test_metrics(self):
        testloader = self.load_test_data()
        model = load_item(self.role, 'model', self.save_folder_name)
        global_protos_total = load_item('Server', 'global_protos', self.save_folder_name)
        if global_protos_total is not None:
            global_protos = global_protos_total[self.id]

        model.eval()
        self.shared_branch.eval()
        self.dec_branch.eval()

        shared_branch = self.shared_branch
        dec_branch = self.dec_branch

        test_acc = 0
        test_num = 0

        class_correct = {i: 0 for i in range(self.num_classes)}
        class_total = {i: 0 for i in range(self.num_classes)}

        if global_protos_total is not None:
            # 1. Ensure order consistency between prototypes and class IDs
            sorted_protos = OrderedDict(sorted(global_protos.items()))

            ordered_proto_list = [proto.to(self.device) for proto in sorted_protos.values() if proto is not None]
            ordered_class_ids = [class_id for class_id, proto in sorted_protos.items() if proto is not None]

            if not ordered_proto_list:
                self.class_accuracies = {i: 0.0 for i in range(self.num_classes)}
                return 0, 1e-5, 0

            global_protos_tensor = torch.stack(ordered_proto_list)

            with torch.no_grad():
                for x, y in testloader:
                    if type(x) == type([]):
                        x[0] = x[0].to(self.device)
                    else:
                        x = x.to(self.device)
                    y = y.to(self.device)

                    # Feature extraction
                    base_rep = model.base(x)
                    # Inference using only the decision branch
                    dec_rep = dec_branch(base_rep)

                    # Similarity calculation
                    dec_distances = torch.cdist(dec_rep, global_protos_tensor, p=2)

                    S_neg = -dec_distances

                    # Collaborative decision (currently Decision Branch only)
                    S_final = S_neg

                    # Get prediction results
                    predictions_indices = torch.argmax(S_final, dim=1)
                    # Map indices back to correct class IDs
                    predictions = torch.tensor([ordered_class_ids[i] for i in predictions_indices]).to(self.device)

                    # Update total accuracy
                    test_acc += (torch.sum(predictions == y)).item()
                    test_num += y.shape[0]

                    # Update per-class statistics
                    for i, (pred, true_label) in enumerate(zip(predictions, y)):
                        true_class = true_label.item()
                        class_total[true_class] += 1
                        if pred == true_label:
                            class_correct[true_class] += 1

            # Calculate per-class accuracy
            class_acc = {}
            for class_id in range(self.num_classes):
                if class_total[class_id] > 0:
                    class_acc[class_id] = class_correct[class_id] / class_total[class_id]
                else:
                    class_acc[class_id] = 0.0

            self.class_accuracies = class_acc
            self.last_round_acc = test_acc / test_num if test_num > 0 else 0

            return test_acc, test_num, 0
        else:
            self.class_accuracies = {i: 0.0 for i in range(self.num_classes)}
            return 0, 1e-5, 0
