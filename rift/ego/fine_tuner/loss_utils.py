import torch
import torch.nn.functional as F


def regret_kl_trust(
    pretrained_logits: torch.Tensor,  # (bs, G) - Already masked with -inf
    group_advantage: torch.Tensor,    # (bs, G) - Already masked and normalized
    gap_free: float = 2.0,            # Gap at which trust starts to decrease
    gap_full: float = 5.0,            # Gap at which trust reaches min_trust
    max_trust: float = 1.0,           # Upper bound of the trust score
    min_trust: float = 0.5,          # Lower bound to ensure KL doesn't vanish completely
) -> torch.Tensor:
    """
    Calculates the KL divergence weight (trust score) based on teacher regret.
    
    The trust score decreases as the 'Regret' (Gap) of the teacher increases.
    Regret is defined as the difference between the maximum possible advantage 
    and the expected advantage under the teacher's distribution.
    """
    
    # Get teacher probability distribution
    # Softmax handles -inf in logits correctly (results in 0.0)
    probs_t = F.softmax(pretrained_logits, dim=-1)  # (bs, G)

    # Calculate Expected Advantage: E[A] = sum(p_i * A_i)
    # For masked entries, probs_t is 0, so they don't contribute to the sum
    exp_adv_t = (probs_t * group_advantage).sum(dim=-1)  # (bs,)

    # Get Maximum Advantage in the group: max(A)
    # Max handles -inf correctly by ignoring masked positions
    max_adv = group_advantage.max(dim=-1)[0]  # (bs,)

    # Calculate Regret (Gap)
    # Gap = Max Advantage - Teacher's Expected Advantage
    # A large gap means the teacher is "missing" the best actions.
    gap = (max_adv - exp_adv_t).clamp(min=0.0)  # (bs,)

    # Linear trust schedule
    #    gap in [gap_free, gap_full] -> trust in [max_trust, min_trust]
    t = (gap - gap_free) / (gap_full - gap_free)  # (B,)
    t = t.clamp(0.0, 1.0)

    trust = max_trust - t * (max_trust - min_trust)
    trust = trust.clamp(min=min_trust, max=max_trust)

    return trust

def regret_temp_scale(logits, advantages, base_temp=1.0, lambda_regret=0.5, gap_margin=2.0, T_max=2.0):
    """
    Scale logits temperature based on regret (max advantage - expected advantage).
    Higher regret leads to higher temperature (more exploration).
    Parameters
    ----------
    logits : torch.Tensor
        (batch_size, num_candidates) - raw logits for candidate trajectories.
    advantages : torch.Tensor
        (batch_size, num_candidates) - advantage values for candidate trajectories.
    base_temp : float
        Base temperature for scaling.
    lambda_regret : float
        Scaling factor for regret influence.
    gap_margin : float
        Margin for regret to start influencing temperature.
    T_max : float
        Maximum temperature cap.
    """
    # extract probabilities and expected advantage
    probs = F.softmax(logits, dim=-1)
    expected_adv = (probs * advantages).sum(dim=-1)
    max_adv = advantages.max(dim=-1)[0]
    
    # compute gap
    gap = max_adv - expected_adv
    
    # Dynamic temperature: the larger the gap, the higher the temperature
    dynamic_T = base_temp + lambda_regret * F.relu(gap - gap_margin).detach()
    dynamic_T = torch.clamp(dynamic_T, max=T_max)
    
    # Recalculate logits
    scaled_logits = logits / dynamic_T.unsqueeze(-1)
    
    return scaled_logits