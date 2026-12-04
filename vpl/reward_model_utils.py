import torch.nn as nn
import torch
import torch.nn.functional as F
from utils.data_utils import MAX_LENGTH, SAMPLE_RATE
from transformers import Trainer
import math
from utils.metric_utils import accuracy
from huggingface_hub import PyTorchModelHubMixin

## Model implementation is from https://github.com/WEIRDLabUW/vpl_llm. This is the implementation of the VPL paper cited in the report.

def per_sample_loss(rewards_chosen, rewards_rejected):
    return -nn.functional.logsigmoid(rewards_chosen - rewards_rejected)

def loss_fn(rewards_chosen, rewards_rejected):
    return torch.mean(per_sample_loss(rewards_chosen, rewards_rejected))

def compute_loss(eval_preds):
    rewards_chosen, rewards_rejected, mean, log_var, z = eval_preds.predictions

    rewards_chosen = torch.from_numpy(rewards_chosen)
    rewards_rejected = torch.from_numpy(rewards_rejected)

    loss_val = loss_fn(rewards_chosen, rewards_rejected)
    acc = accuracy(rewards_chosen, rewards_rejected)

    return {
        "accuracy": acc.item(),
        "loss_val": loss_val.item(),
    }

class PairEncoder(nn.Module):
    """
    Model to encode pairs of accepted and rejected responses
    """

    def __init__(self, embed_dim, hidden_dim, output_dim, max_length=MAX_LENGTH, sample_rate=SAMPLE_RATE):
        super(PairEncoder, self).__init__()

        self._model = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, e_c, e_r):
        x = torch.cat([e_c, e_r], dim=1)
        return self._model(x)


class Decoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(Decoder, self).__init__()
        self._model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, xc, xr, z):
        xc = torch.cat([xc, z], dim=1)
        xr = torch.cat([xr, z], dim=1)
        rc = self._model(xc)
        rr = self._model(xr)
        return rc, rr

class SequenceEncoder(nn.Module):
    """
    Model to encode sequence of responses
    """

    def __init__(self, input_dim, latent_dim):
        super(SequenceEncoder, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        self.linear = nn.Identity()
        self.w_q = nn.Linear(input_dim, input_dim)
        self.w_k = nn.Linear(input_dim, input_dim)
        self.w_v = nn.Linear(input_dim, input_dim)
        self.mean_layer = nn.Linear(input_dim, latent_dim)
        self.log_var_layer = nn.Linear(input_dim, latent_dim)
        self.layer_norm = nn.Identity()     # nn.LayerNorm(latent_dim)

    def forward(
        self, sequences, seq_start_end
    ):  # (C_1+C_2+...+C_n, D), [(0, C_1), (C_1, C_1+C_2), ..., (C_1+...+C_n-1, C_1+...+C_n)]
        outputs = []
        for start, end in seq_start_end:
            context = sequences[start:end].reshape((end - start, self.input_dim))  # C_i x D
            q = self.w_q(context)
            k = self.w_k(context)
            attention_scores = torch.matmul(
                q, k.transpose(0, 1)
            )
            attention_scores = attention_scores / (context.shape[-1] ** 0.5)
            attention_weights = F.softmax(attention_scores, dim=-1)  # C_i x C_i
            weighted_values = torch.matmul(attention_weights, self.w_v(context))  # C_i x D
            output = torch.mean(weighted_values, dim=0)  # D
            outputs.append(output)
        outputs = torch.stack(outputs, dim=0)  # n x D

        mean = self.layer_norm(self.mean_layer(outputs))
        log_var = self.layer_norm(self.log_var_layer(outputs))
        return mean, log_var

class RewardModel(
    nn.Module,
    PyTorchModelHubMixin, 
):
    def __init__(
        self,
        encoder_embed_dim,
        decoder_embed_dim,
        hidden_dim,
        latent_dim,
        fixed_contexts=False,
        fixed_llm_embeddings=False,
        use_causal_lm=False,
        use_attention_layer=False,
        use_transformer=False,
        concat_chosen_rejected=False
    ):
        super(RewardModel, self).__init__()
        self.pair_encoder = PairEncoder(2*encoder_embed_dim, hidden_dim, latent_dim)
        self.sequence_encoder = SequenceEncoder(latent_dim, latent_dim)
        self.decoder = Decoder(decoder_embed_dim + latent_dim, hidden_dim)

        self.latent_dim = latent_dim
        self.fixed_contexts = fixed_contexts
        self.fixed_llm_embeddings = fixed_llm_embeddings
        self.use_causal_lm = use_causal_lm
        self.use_attention_layer = use_attention_layer
        self.use_transformer = use_transformer
        self.concat_chosen_rejected = concat_chosen_rejected

        self.saved_embeddings = torch.Tensor(4, latent_dim)
        self.saved_embeddings.uniform_(-1, 1)

    def encode_pair(self, context_chosen, context_rejected):
        return self.pair_encoder(context_chosen, context_rejected)

    def encode_sequence(self, pair_embeddings, seq_start_end):
        return self.sequence_encoder(pair_embeddings, seq_start_end)

    def decode(self, e_c, e_r, z):
        return self.decoder(e_c, e_r, z)

    def reparameterization(self, mean, std):
        epsilon = torch.randn_like(std).to(mean.device)  # sampling epsilon
        z = mean + std * epsilon                         # reparameterization trick
        z = F.normalize(z, p=2, dim=-1) * math.sqrt(z.shape[-1])
        return z

    def forward(
        self,
        chosen_input_ids,
        rejected_input_ids,
        context_ids_chosen,
        context_ids_rejected,
        seq_start_end,
        sr = SAMPLE_RATE
    ):
        if len(context_ids_chosen.shape) == 3:
            B, C, len_sample = context_ids_chosen.shape
            context_ids_chosen = context_ids_chosen.reshape((B*C, len_sample))
            context_ids_rejected = context_ids_rejected.reshape((B*C, len_sample))

        pair_embed = self.encode_pair(context_ids_chosen, context_ids_rejected)

        mean, log_var = self.encode_sequence(pair_embed, seq_start_end)

        mean = torch.clamp(mean, -1, 1)
        log_var = torch.clamp(log_var, -1, 1)

        z = self.reparameterization(mean, torch.exp(0.5 * log_var))

        if not self.training:
            z = mean
        reward_chosen, reward_rejected = self.decode(chosen_input_ids, rejected_input_ids, z)

        return reward_chosen, reward_rejected, mean, log_var, z

class RewardTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        embeddings_chosen = inputs["chosen_input_ids"]
        embeddings_rejected = inputs["rejected_input_ids"]

        contexts_embeddings_chosen = inputs["context_ids_chosen"]
        B, C, len_sequence = contexts_embeddings_chosen.shape
        contexts_embeddings_chosen = contexts_embeddings_chosen.reshape((B*C, len_sequence))

        contexts_embeddings_rejected = inputs["context_ids_rejected"]
        contexts_embeddings_rejected = contexts_embeddings_rejected.reshape((B*C, len_sequence))

        seq_start_end = inputs["seq_start_end"]
        rewards_chosen, rewards_rejected, mean, log_var, z = model(
            embeddings_chosen,
            embeddings_rejected,
            contexts_embeddings_chosen,
            contexts_embeddings_rejected,
            seq_start_end,
        )

        reproduction_loss = loss_fn(rewards_chosen, rewards_rejected)

        loss = reproduction_loss
        accuracy = torch.mean((rewards_chosen > rewards_rejected).float())
        if not return_outputs and self.state.global_step % self.args.logging_steps == 0:
            self.log(
                {
                    "train_recon_loss": reproduction_loss.mean().item(),
                    "train_accuracy": accuracy.mean().item(),
                    "rewards_chosen": rewards_chosen.mean().item(),
                    "rewards_rejected": rewards_rejected.mean().item(),
                    "embeddings_chosen": embeddings_chosen.mean().item(),
                    "embeddings_rejected": embeddings_rejected.mean().item(),
                    "mean": mean.mean().item(),
                    "log_var": log_var.mean().item()
                }
            )
        
        if return_outputs:
            return loss, {
                "rewards_chosen": rewards_chosen,
                "rewards_rejected": rewards_rejected,
                "mean": mean,
                "log_var": log_var,
                "z": z,
            }
        return loss



