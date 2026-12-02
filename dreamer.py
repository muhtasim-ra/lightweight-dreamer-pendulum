"""
Lightweight Dreamer (V1) for vector-state control, e.g. Gymnasium InvertedPendulum-v4.

Follows Hafner et al., "Dream to Control: Learning Behaviors by Latent Imagination" (ICLR 2020),
with the CNN encoder/decoder replaced by MLPs over the state vector.

  python dreamer.py --env InvertedPendulum-v4 --steps 100000 --seed 0
  python dreamer.py --horizon 7 --no_value          # ablation: no value model
  python dreamer.py --size tiny                     # compression study (tiny/small/medium/base)
  python dreamer.py --pixels --steps 50000          # learn from 64x64 rendered frames (CNN, as in the paper)
"""
import argparse, csv, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torch.distributions as td
import gymnasium as gym


# --------------------------------------------------------------------------- replay buffer
class Replay:
    """Flat buffer of steps. Row t = (obs_t, action that led to obs_t, reward received at obs_t,
    is_first, is_terminal). Episode boundaries are marked with is_first, so chunks may cross
    episodes and the RSSM state is reset there (handles very short early episodes)."""
    def __init__(self, obs_shape, act_dim, capacity):
        obs_shape = (obs_shape,) if isinstance(obs_shape, int) else tuple(obs_shape)
        dtype = np.uint8 if len(obs_shape) == 3 else np.float32   # images are stored as uint8
        self.o = np.zeros((capacity, *obs_shape), dtype)
        self.a = np.zeros((capacity, act_dim), np.float32)
        self.r = np.zeros((capacity,), np.float32)
        self.first = np.zeros((capacity,), np.float32)
        self.term = np.zeros((capacity,), np.float32)
        self.n, self.cap = 0, capacity

    def add(self, o, a, r, first, term):
        i = self.n % self.cap
        self.o[i], self.a[i], self.r[i], self.first[i], self.term[i] = o, a, r, first, term
        self.n += 1

    def sample(self, batch, length, device):
        size = min(self.n, self.cap)
        start = np.random.randint(0, size - length, size=batch)
        idx = (start[:, None] + np.arange(length)[None]) % self.cap
        if self.n > self.cap:  # avoid chunks that wrap over the write pointer
            idx = (idx + self.n) % self.cap
        t = lambda x: torch.as_tensor(x[idx], device=device)
        first = t(self.first); first[:, 0] = 1.0  # every chunk starts fresh
        return dict(obs=t(self.o), action=t(self.a), reward=t(self.r), first=first, term=t(self.term))


# --------------------------------------------------------------------------- networks
def mlp(inp, out, hidden=200, layers=2, act=nn.ELU):
    mods, d = [], inp
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), act()]; d = hidden
    mods.append(nn.Linear(d, out))
    return nn.Sequential(*mods)


# Model-size presets for the compression study: (deter, stoch, hidden). "base" = paper sizes.
SIZES = dict(base=(200, 30, 200), medium=(100, 16, 100), small=(50, 8, 50), tiny=(24, 4, 24))


class ConvEncoder(nn.Module):
    """Paper's image encoder: 4 conv layers (k4, s2), 64x64x3 -> 1024 (depth 32)."""
    def __init__(self, depth=32):
        super().__init__()
        d = depth
        self.net = nn.Sequential(nn.Conv2d(3, d, 4, 2), nn.ReLU(), nn.Conv2d(d, 2 * d, 4, 2), nn.ReLU(),
                                 nn.Conv2d(2 * d, 4 * d, 4, 2), nn.ReLU(), nn.Conv2d(4 * d, 8 * d, 4, 2), nn.ReLU(),
                                 nn.Flatten())
        self.out_dim = 32 * d

    def forward(self, obs):                     # obs: [..., 3, 64, 64] uint8
        lead = obs.shape[:-3]
        x = obs.reshape(-1, *obs.shape[-3:]).float() / 255.0 - 0.5
        return self.net(x).reshape(*lead, -1)


class ConvDecoder(nn.Module):
    """Paper's image decoder: feature -> 1024 -> 4 transposed convs -> 64x64x3 mean image."""
    def __init__(self, feat_dim, depth=32):
        super().__init__()
        d = depth
        self.fc = nn.Linear(feat_dim, 32 * d)
        self.net = nn.Sequential(nn.ConvTranspose2d(32 * d, 4 * d, 5, 2), nn.ReLU(),
                                 nn.ConvTranspose2d(4 * d, 2 * d, 5, 2), nn.ReLU(),
                                 nn.ConvTranspose2d(2 * d, d, 6, 2), nn.ReLU(), nn.ConvTranspose2d(d, 3, 6, 2))

    def forward(self, feat):
        lead = feat.shape[:-1]
        x = self.fc(feat.reshape(-1, feat.shape[-1]))[:, :, None, None]
        return self.net(x).reshape(*lead, 3, 64, 64)


def image_target(obs):
    return obs.float() / 255.0 - 0.5


class PixelObs(gym.ObservationWrapper):
    """Replace the state vector by a rendered 64x64 RGB frame (channels first, uint8)."""
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(0, 255, (3, 64, 64), np.uint8)

    def observation(self, obs):
        return np.ascontiguousarray(self.env.render().transpose(2, 0, 1))


def make_env(env_id, pixels=False):
    if pixels:
        return PixelObs(gym.make(env_id, render_mode="rgb_array", width=64, height=64))
    return gym.make(env_id)


class RSSM(nn.Module):
    """Recurrent State-Space Model: deterministic h (GRU) + stochastic Gaussian s."""
    def __init__(self, act_dim, embed_dim, deter=200, stoch=30, hidden=200, min_std=0.1):
        super().__init__()
        self.deter, self.stoch, self.min_std = deter, stoch, min_std
        self.inp = nn.Sequential(nn.Linear(stoch + act_dim, hidden), nn.ELU())
        self.gru = nn.GRUCell(hidden, deter)
        self.prior_net = nn.Sequential(nn.Linear(deter, hidden), nn.ELU(), nn.Linear(hidden, 2 * stoch))
        self.post_net = nn.Sequential(nn.Linear(deter + embed_dim, hidden), nn.ELU(), nn.Linear(hidden, 2 * stoch))

    def initial(self, batch, device):
        z = lambda n: torch.zeros(batch, n, device=device)
        return dict(mean=z(self.stoch), std=z(self.stoch), stoch=z(self.stoch), deter=z(self.deter))

    def _dist_stats(self, x):
        mean, std = x.chunk(2, -1)
        return mean, F.softplus(std) + self.min_std

    def img_step(self, state, action, sample=True):
        """Prior p(s_t | h_t), h_t = f(h_{t-1}, s_{t-1}, a_{t-1}). Used for imagination."""
        x = self.inp(torch.cat([state["stoch"], action], -1))
        deter = self.gru(x, state["deter"])
        mean, std = self._dist_stats(self.prior_net(deter))
        stoch = mean + std * torch.randn_like(std) if sample else mean
        return dict(mean=mean, std=std, stoch=stoch, deter=deter)

    def obs_step(self, state, action, embed, first):
        """Posterior q(s_t | h_t, o_t). Resets the state where a new episode begins."""
        keep = (1.0 - first)[:, None]
        state = {k: v * keep for k, v in state.items()}
        action = action * keep
        prior = self.img_step(state, action)
        mean, std = self._dist_stats(self.post_net(torch.cat([prior["deter"], embed], -1)))
        stoch = mean + std * torch.randn_like(std)
        return dict(mean=mean, std=std, stoch=stoch, deter=prior["deter"]), prior

    def observe(self, embed, action, first):
        """Run over a [B, T] sequence; returns stacked posteriors and priors."""
        B, T = embed.shape[:2]
        state = self.initial(B, embed.device)
        posts, priors = [], []
        for t in range(T):
            state, prior = self.obs_step(state, action[:, t], embed[:, t], first[:, t])
            posts.append(state); priors.append(prior)
        stack = lambda xs: {k: torch.stack([x[k] for x in xs], 1) for k in xs[0]}
        return stack(posts), stack(priors)

    @staticmethod
    def feat(state):
        return torch.cat([state["stoch"], state["deter"]], -1)


class Actor(nn.Module):
    """Tanh-transformed Gaussian policy; rsample() gives reparameterized (analytic) gradients."""
    def __init__(self, feat_dim, act_dim, init_std=5.0, min_std=1e-4, mean_scale=5.0, hidden=200):
        super().__init__()
        self.net = mlp(feat_dim, 2 * act_dim, hidden=hidden, layers=3)
        self.raw_init_std = np.log(np.exp(init_std) - 1)
        self.min_std, self.mean_scale = min_std, mean_scale

    def forward(self, feat, deterministic=False):
        mean, std = self.net(feat).chunk(2, -1)
        mean = self.mean_scale * torch.tanh(mean / self.mean_scale)
        std = F.softplus(std + self.raw_init_std) + self.min_std
        if deterministic:
            return torch.tanh(mean)
        return torch.tanh(mean + std * torch.randn_like(std))


# --------------------------------------------------------------------------- agent
class Dreamer:
    def __init__(self, obs_dim, act_dim, act_scale, cfg, device):
        self.cfg, self.device, self.act_dim, self.obs_dim = cfg, device, act_dim, obs_dim
        self.act_scale = torch.as_tensor(act_scale, device=device, dtype=torch.float32)
        deter, stoch, hid = cfg.deter, cfg.stoch, cfg.hidden
        if cfg.pixels:                                      # paper's CNN encoder/decoder
            self.encoder = ConvEncoder(cfg.cnn_depth).to(device); embed = self.encoder.out_dim
        else:                                               # lightweight MLP over the state vector
            embed = hid; self.encoder = mlp(obs_dim, embed, hidden=hid).to(device)
        self.rssm = RSSM(act_dim, embed, deter=deter, stoch=stoch, hidden=hid).to(device)
        fdim = self.rssm.deter + self.rssm.stoch
        self.decoder = (ConvDecoder(fdim, cfg.cnn_depth) if cfg.pixels else mlp(fdim, obs_dim, hidden=hid)).to(device)
        self.reward = mlp(fdim, 1, hidden=hid).to(device)
        self.cont = mlp(fdim, 1, hidden=hid).to(device)     # predicts 1 - terminal (Pendulum-v4 terminates)
        self.actor = Actor(fdim, act_dim, init_std=cfg.init_std, hidden=hid).to(device)
        self.critic = mlp(fdim, 1, hidden=hid, layers=3).to(device)
        self.world = nn.ModuleList([self.encoder, self.rssm, self.decoder, self.reward, self.cont])
        self.opt_model = torch.optim.Adam(self.world.parameters(), lr=cfg.model_lr, eps=1e-7)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr, eps=1e-7)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr, eps=1e-7)
        self.reset()

    def n_params(self):
        count = lambda m: sum(p.numel() for p in m.parameters())
        return dict(world=count(self.world), actor=count(self.actor), critic=count(self.critic),
                    total=count(self.world) + count(self.actor) + count(self.critic))

    def save(self, path):
        torch.save(dict(cfg=vars(self.cfg), obs_dim=self.obs_dim, act_scale=self.act_scale.cpu().numpy(),
                        world=self.world.state_dict(), actor=self.actor.state_dict(),
                        critic=self.critic.state_dict()), path)

    # ---- acting in the real environment (posterior filtering, as in the paper)
    def reset(self):
        self.state = self.rssm.initial(1, self.device)
        self.prev_action = torch.zeros(1, self.act_dim, device=self.device)

    @torch.no_grad()
    def act(self, obs, first, explore=True):
        o = torch.as_tensor(obs, device=self.device)
        o = (o if self.cfg.pixels else o.float())[None]
        f = torch.tensor([float(first)], device=self.device)
        self.state, _ = self.rssm.obs_step(self.state, self.prev_action, self.encoder(o), f)
        a = self.actor(RSSM.feat(self.state), deterministic=not explore)
        if explore:  # Gaussian exploration noise (paper: 0.3)
            a = torch.clamp(a + self.cfg.expl_noise * torch.randn_like(a), -1, 1)
        self.prev_action = a
        return (a * self.act_scale)[0].cpu().numpy(), a[0].cpu().numpy()

    # ---- one gradient step on world model, then actor and critic in imagination
    def train_step(self, batch):
        cfg = self.cfg
        # 1) world model: reconstruction + reward + continue + KL(posterior || prior)
        embed = self.encoder(batch["obs"])
        post, prior = self.rssm.observe(embed, batch["action"], batch["first"])
        feat = RSSM.feat(post)
        target = image_target(batch["obs"]) if cfg.pixels else batch["obs"]
        rec_loss = F.mse_loss(self.decoder(feat), target, reduction="none").flatten(2).sum(-1).mean()
        rew_loss = F.mse_loss(self.reward(feat).squeeze(-1), batch["reward"])
        cont_loss = F.binary_cross_entropy_with_logits(self.cont(feat).squeeze(-1), 1.0 - batch["term"])
        kl = td.kl_divergence(td.Normal(post["mean"], post["std"]), td.Normal(prior["mean"], prior["std"])).sum(-1)
        kl_loss = torch.clamp(kl.mean(), min=cfg.free_nats)
        model_loss = rec_loss + rew_loss + cont_loss + cfg.kl_scale * kl_loss
        self.opt_model.zero_grad(); model_loss.backward()
        nn.utils.clip_grad_norm_(self.world.parameters(), 100.0); self.opt_model.step()

        # 2) imagine H steps from every posterior state (start states are detached)
        start = {k: v.detach().reshape(-1, v.shape[-1]) for k, v in post.items()}
        for p in list(self.world.parameters()) + list(self.critic.parameters()):
            p.requires_grad_(False)  # gradients flow THROUGH the model to the actor, but don't update it
        state, feats = start, [RSSM.feat(start)]
        for _ in range(cfg.horizon):
            state = self.rssm.img_step(state, self.actor(feats[-1]))
            feats.append(RSSM.feat(state))
        feats = torch.stack(feats, 0)                                  # [H+1, N, F]
        rewards = self.reward(feats[1:]).squeeze(-1)                   # r_1..r_H
        discount = cfg.gamma * torch.sigmoid(self.cont(feats[1:])).squeeze(-1)
        values = self.critic(feats).squeeze(-1)                        # v_0..v_H
        if cfg.no_value:
            values = torch.zeros_like(values)                          # ablation: only rewards within H
        returns = lambda_return(rewards, values, discount, cfg.lam)    # V_lambda(s_0..s_{H-1})
        weights = torch.cumprod(torch.cat([torch.ones_like(discount[:1]), discount[:-1]], 0), 0).detach()
        actor_loss = -(weights * returns).mean()
        self.opt_actor.zero_grad(); actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 100.0); self.opt_actor.step()
        for p in list(self.world.parameters()) + list(self.critic.parameters()):
            p.requires_grad_(True)

        # 3) critic regresses V_lambda targets on detached imagined states
        critic_loss = torch.tensor(0.0)
        if not cfg.no_value:
            v = self.critic(feats[:-1].detach()).squeeze(-1)
            critic_loss = (weights * 0.5 * (v - returns.detach()) ** 2).mean()
            self.opt_critic.zero_grad(); critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 100.0); self.opt_critic.step()

        return dict(model=model_loss.item(), rec=rec_loss.item(), rew=rew_loss.item(), kl=kl.mean().item(),
                    actor=actor_loss.item(), critic=critic_loss.item())


def lambda_return(rewards, values, discount, lam):
    """V_lambda (paper Eq. 6). rewards/discount: [H, N] for steps 1..H, values: [H+1, N] for 0..H."""
    H = rewards.shape[0]
    ret, out = values[-1], []
    for t in reversed(range(H)):
        ret = rewards[t] + discount[t] * ((1 - lam) * values[t + 1] + lam * ret)
        out.append(ret)
    return torch.stack(out[::-1], 0)                                   # [H, N]


def load_agent(path, device="cpu"):
    """Rebuild a trained agent from a checkpoint written by Dreamer.save()."""
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = argparse.Namespace(**ck["cfg"])
    agent = Dreamer(ck["obs_dim"], len(ck["act_scale"]), ck["act_scale"], cfg, device)
    agent.world.load_state_dict(ck["world"]); agent.actor.load_state_dict(ck["actor"])
    agent.critic.load_state_dict(ck["critic"])
    return agent, cfg


def run_name(cfg):
    tags = [f"H{cfg.horizon}"]
    if cfg.size != "base" or cfg.custom_size: tags.append(f"{cfg.size if not cfg.custom_size else 'custom'}"
                                                           f"-d{cfg.deter}s{cfg.stoch}h{cfg.hidden}")
    if cfg.pixels: tags.append("pixels")
    if cfg.no_value: tags.append("novalue")
    if cfg.train_steps != 100: tags.append(f"ts{cfg.train_steps}")
    if cfg.tag: tags.append(cfg.tag)
    return f"dreamer_{cfg.env}_{'_'.join(tags)}_s{cfg.seed}"


# --------------------------------------------------------------------------- training loop
def evaluate(agent, env, episodes, seed):
    total = 0.0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + 1000 + ep); agent.reset(); first, done = True, False
        while not done:
            a, _ = agent.act(obs, first, explore=False); first = False
            obs, r, term, trunc, _ = env.step(a); total += r; done = term or trunc
    return total / episodes


def parse_cfg(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="InvertedPendulum-v4")
    p.add_argument("--steps", type=int, default=30_000)
    p.add_argument("--prefill", type=int, default=5_000)       # random-action steps before training
    p.add_argument("--train_every", type=int, default=250)     # env steps between training phases (paper: 1000)
    p.add_argument("--train_steps", type=int, default=100)     # gradient steps per phase (paper: C=100)
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--seq_len", type=int, default=50)
    p.add_argument("--horizon", type=int, default=15)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--free_nats", type=float, default=3.0)
    p.add_argument("--kl_scale", type=float, default=1.0)
    p.add_argument("--model_lr", type=float, default=6e-4)
    p.add_argument("--actor_lr", type=float, default=8e-5)
    p.add_argument("--critic_lr", type=float, default=8e-5)
    p.add_argument("--expl_noise", type=float, default=0.3)
    p.add_argument("--init_std", type=float, default=1.0)    # actor initial std (paper: 5; 5 failed on InvertedPendulum)
    p.add_argument("--no_value", action="store_true")
    p.add_argument("--size", default="base", choices=list(SIZES))   # compression study presets
    p.add_argument("--deter", type=int, default=None)               # override preset: GRU state size
    p.add_argument("--stoch", type=int, default=None)               # override preset: stochastic latent size
    p.add_argument("--hidden", type=int, default=None)              # override preset: MLP width
    p.add_argument("--pixels", action="store_true")                 # learn from 64x64 frames instead of state
    p.add_argument("--cnn_depth", type=int, default=32)
    p.add_argument("--tag", default="")
    p.add_argument("--device", default=None)
    p.add_argument("--no_save", action="store_true")
    p.add_argument("--eval_every", type=int, default=2_500)
    p.add_argument("--eval_episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--logdir", default="runs")
    cfg = p.parse_args(argv)
    d, s_, h = SIZES[cfg.size]
    cfg.custom_size = any(v is not None for v in (cfg.deter, cfg.stoch, cfg.hidden))
    cfg.deter, cfg.stoch, cfg.hidden = cfg.deter or d, cfg.stoch or s_, cfg.hidden or h
    return cfg


def main():
    cfg = parse_cfg()

    np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    env, eval_env = make_env(cfg.env, cfg.pixels), make_env(cfg.env, cfg.pixels)
    obs_shape, act_dim = env.observation_space.shape, env.action_space.shape[0]
    agent = Dreamer(obs_shape[0], act_dim, env.action_space.high, cfg, device)
    replay = Replay(obs_shape, act_dim, capacity=cfg.steps + 1000)

    name = run_name(cfg)
    os.makedirs(cfg.logdir, exist_ok=True)
    log = open(os.path.join(cfg.logdir, name + ".csv"), "w", newline=""); writer = csv.writer(log)
    writer.writerow(["step", "eval_return", "train_return", "wall_time_s", "model_loss", "kl", "actor_loss", "critic_loss",
                     "rec_loss", "rew_loss"])
    n_params = agent.n_params()
    print(f"{name} | device={device} | params={n_params['total']:,} (world {n_params['world']:,})")
    best, n_updates, update_time = -np.inf, 0, 0.0

    obs, _ = env.reset(seed=cfg.seed); agent.reset()
    replay.add(obs, np.zeros(act_dim), 0.0, 1.0, 0.0)
    first, ep_ret, recent, metrics, t0 = True, 0.0, [], {}, time.time()
    for step in range(1, cfg.steps + 1):
        if step <= cfg.prefill:
            a_norm = np.random.uniform(-1, 1, act_dim).astype(np.float32); a_env = a_norm * env.action_space.high
        else:
            a_env, a_norm = agent.act(obs, first)
        first = False
        obs, r, term, trunc, _ = env.step(a_env); ep_ret += r
        replay.add(obs, a_norm, r, 0.0, float(term))
        if term or trunc:
            recent.append(ep_ret); ep_ret = 0.0
            obs, _ = env.reset(); agent.reset(); first = True
            replay.add(obs, np.zeros(act_dim), 0.0, 1.0, 0.0)

        if step >= cfg.prefill and step % cfg.train_every == 0:
            tu = time.time()
            for _ in range(cfg.train_steps):
                metrics = agent.train_step(replay.sample(cfg.batch, cfg.seq_len, device))
            update_time += time.time() - tu; n_updates += cfg.train_steps

        if step % cfg.eval_every == 0:
            ev = evaluate(agent, eval_env, cfg.eval_episodes, cfg.seed)
            tr = float(np.mean(recent[-10:])) if recent else 0.0
            writer.writerow([step, ev, tr, round(time.time() - t0, 1), metrics.get("model"), metrics.get("kl"),
                             metrics.get("actor"), metrics.get("critic"), metrics.get("rec"), metrics.get("rew")]); log.flush()
            print(f"step {step:>7} | eval {ev:8.1f} | train {tr:8.1f} | {time.time() - t0:6.0f}s | {metrics}", flush=True)
            if not cfg.no_save and ev >= best:            # keep the latest best-scoring policy
                best = ev; agent.save(os.path.join(cfg.logdir, name + "_best.pt"))
    log.close()
    if not cfg.no_save:
        agent.save(os.path.join(cfg.logdir, name + "_final.pt"))
    meta = dict(name=name, env=cfg.env, size=cfg.size, deter=cfg.deter, stoch=cfg.stoch, hidden=cfg.hidden,
                pixels=cfg.pixels, seed=cfg.seed, steps=cfg.steps, params=n_params, device=device,
                wall_time_s=round(time.time() - t0, 1), updates=n_updates,
                sec_per_update=update_time / max(n_updates, 1), best_eval=float(best))
    with open(os.path.join(cfg.logdir, name + ".json"), "w") as f:
        json.dump(meta, f, indent=1)  # written last: its presence marks a finished run


if __name__ == "__main__":
    main()
