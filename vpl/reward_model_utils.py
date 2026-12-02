import torch.nn as nn
import torch
import torch.nn.functional as F
from utils.data_utils import MAX_LENGTH, SAMPLE_RATE
from transformers import Trainer
import math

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
            context = sequences[start:end].reshape((2, self.input_dim))  # C_i x D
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

class RewardModel(nn.Module):
    def __init__(
        self,
        encoder_embed_dim,
        decoder_embed_dim,
        hidden_dim,
        latent_dim,
        audio_encoder,
        contexts_encoder,
        fixed_contexts=False,
        fixed_llm_embeddings=False,
        use_causal_lm=False,
        use_attention_layer=False,
        use_transformer=False,
        concat_chosen_rejected=False
    ):
        super(RewardModel, self).__init__()
        self.audio_encoder = audio_encoder
        self.contexts_encoder = contexts_encoder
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
        attention_mask_chosen = None,
        attention_mask_rejected = None,
        contexts_attention_mask_chosen = None,
        contexts_attention_mask_rejected = None,
        sr = SAMPLE_RATE
    ):
        rewards_chosen = []
        rewards_rejected = []
        means = []
        log_vars = []
        zs = []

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
        
        rewards_chosen.append(reward_chosen)
        rewards_rejected.append(reward_rejected)
        means.append(mean)
        log_vars.append(log_var)
        zs.append(z)

        return rewards_chosen, rewards_rejected, means, log_vars, zs

class RewardTrainer(Trainer):
    @classmethod
    def per_sample_loss(cls, rewards_chosen, rewards_rejected):
        return -nn.functional.logsigmoid(rewards_chosen - rewards_rejected)

    def loss(self, rewards_chosen, rewards_rejected):
        return torch.mean(self.per_sample_loss(rewards_chosen, rewards_rejected))
    
    def get_context_embeddings(self, model, input_ids, attention_mask):
        print("input ids shape: ", input_ids.shape)
        result = model.contexts_encoder(
            input_values=torch.squeeze(input_ids),
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        last_hidden_state = result.hidden_states[-1]

        frame_mask = model.contexts_encoder._get_feature_vector_attention_mask(
            last_hidden_state.shape[1], attention_mask
        ).float()   

        print("last_hidden_state shape", last_hidden_state.shape)

        weights_for_non_padding = frame_mask * torch.arange(
            start=1, end=last_hidden_state.shape[1] + 1
        ).unsqueeze(0).to(attention_mask.device).float()
        sum_embeddings = torch.sum(last_hidden_state * weights_for_non_padding.unsqueeze(-1),
                                    dim=1)
        num_of_none_padding_tokens = torch.sum(weights_for_non_padding, dim=-1).unsqueeze(-1)
        return sum_embeddings / num_of_none_padding_tokens

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        batch_size = inputs["chosen_input_ids"].shape[0]

        embeddings = model.audio_encoder(
            input_values=torch.concatenate(
                [
                    inputs["chosen_input_ids"],
                    inputs["rejected_input_ids"],
                ],
                dim=0,
            ),
            attention_mask=torch.concatenate(
                [
                    inputs["attention_mask_chosen"],
                    inputs["attention_mask_rejected"],
                ],
                dim=0,
            ),
        )[0]
        embeddings_chosen = embeddings[:batch_size]
        embeddings_rejected = embeddings[batch_size:]

        embeddings_chosen = embeddings[:batch_size]
        embeddings_rejected = embeddings[batch_size:]

        input_ids_chosen = inputs["context_ids_chosen"]
        B, C, len_sequence = input_ids_chosen.shape
        input_ids_chosen = input_ids_chosen.reshape((B*C, len_sequence))
        ## TODO: make sure padding returns attention mask or make attention mask
        attention_mask_chosen = inputs["contexts_attention_mask_chosen"]
        attention_mask_chosen = attention_mask_chosen.reshape((B*C, len_sequence))
        input_ids_rejected = inputs["context_ids_rejected"]
        input_ids_rejected = input_ids_rejected.reshape((B*C, len_sequence))
        attention_mask_rejected = inputs["contexts_attention_mask_rejected"]
        attention_mask_rejected = attention_mask_rejected.reshape((B*C, len_sequence))

        with torch.no_grad():
            print("input ids chosen shape:", input_ids_chosen.shape)
            print("attention mask shape: ", attention_mask_chosen.shape)
            contexts_embeddings_chosen = self.get_context_embeddings(model, input_ids_chosen, attention_mask_chosen)
            contexts_embeddings_rejected = self.get_context_embeddings(model, input_ids_rejected, attention_mask_rejected)
        
        seq_start_end = inputs["seq_start_end"]
        rewards_chosen, rewards_rejected, mean, log_var, z = model(
            embeddings_chosen,
            embeddings_rejected,
            contexts_embeddings_chosen,
            contexts_embeddings_rejected,
            seq_start_end,
            attention_mask_chosen=inputs["attention_mask_chosen"],
            attention_mask_rejected=inputs["attention_mask_rejected"],
        )

        reproduction_loss = self.loss(rewards_chosen, rewards_rejected)
        # if self.kl_loss_weight == 0:
        loss = reproduction_loss
        accuracy = torch.mean((rewards_chosen > rewards_rejected).float())
        if not return_outputs:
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
        # else:
        #     kld = -0.5 * torch.sum(1 + log_var - mean.pow(2) - log_var.exp(), dim=1).mean()

        #     kld = self.kl_loss_weight * kld
        #     loss = reproduction_loss + kld
        #     accuracy = torch.mean((rewards_chosen > rewards_rejected).float())
        #     print(
        #         {
        #             "train_recon_loss": reproduction_loss.mean().item(),
        #             "train_kld": kld.mean().item(),
        #             "train_accuracy": accuracy.mean().item(),
        #             "rewards_chosen": rewards_chosen.mean().item(),
        #             "rewards_rejected": rewards_rejected.mean().item(),
        #             "embeddings_chosen": embeddings_chosen.mean().item(),
        #             "embeddings_rejected": embeddings_rejected.mean().item(),
        #             "mean": mean.mean().item(),
        #             "log_var": log_var.mean().item()
        #         }
        #     )
        #     if not return_outputs:
        #         self.log(
        #             {
        #                 "train_recon_loss": reproduction_loss.mean().item(),
        #                 "train_kld": kld.mean().item(),
        #                 "train_accuracy": accuracy.mean().item(),
        #                 "rewards_chosen": rewards_chosen.mean().item(),
        #                 "rewards_rejected": rewards_rejected.mean().item(),
        #                 "embeddings_chosen": embeddings_chosen.mean().item(),
        #                 "embeddings_rejected": embeddings_rejected.mean().item(),
        #                 "mean": mean.mean().item(),
        #                 "log_var": log_var.mean().item()
        #             }
        #         )
        
        if return_outputs:
            return loss, {
                "rewards_chosen": rewards_chosen,
                "rewards_rejected": rewards_rejected,
                "mean": mean,
                "log_var": log_var,
                "z": z,
            }
        return loss



