"""What is proven about the online policies of ``online.py``: statements, proofs and constants.

Setting (model (a) of PLAN.md, Step 1; c is the distance between nodes). Before interval t a policy fixes the
placement p^t = (p_1, ..., p_n) of the n functions on distinct nodes and pays M(p^{t-1}, p^t), where
M(p, q) = sum_j mu_j c(p_j, q_j), mu_j the cost of moving function j by one unit of distance; only then does the
interval's traffic appear, of total rate Lambda_t, and cost C_t(p^t) = A_t(p_1) + B_t(p_n) + Hop_t(p^t). The volume
profile w = (w_0, ..., w_n) scales the entry (A_t is Lambda_t w_0-Lipschitz), the exit (B_t, Lambda_t w_n) and each
hop: Hop_t(p) = Lambda_t sum_h w_h c(p_h, p_{h+1}), hop h joining functions h and h + 1. Eq. 1 has w = (1, ..., 1) and
one mu; then rho = mu / Lambda, Lambda the rate of an interval (the largest one, Lambda_max = max_t Lambda_t, if the
rates differ). OPT is the offline optimum from the same start p^0, o^t its placement in interval t, serve(OPT) and
move(OPT) its two costs. A bound cost <= a serve(OPT) + b move(OPT) + const makes a policy max(a, b)-competitive.


Theorem 1 (lower bound; Eq. 1, every n)
---------------------------------------
No deterministic policy is better than max(3, 1 + 2 / (n rho))-competitive on all metrics.

Two groups of n nodes, at distance 1 inside a group and d between groups (``two_groups``); an interval's
traffic has both ends at the first node of one group. The adversary keeps the traffic in the same group
until the policy's chain lies wholly in that group, then switches it to the other one.
- Every interval costs the policy at least b + u, the least cost of a chain not wholly in the traffic's
  group: b = Lambda n is the least cost of a chain wholly in it and u = Lambda (2 d - 2) (b = 0 and
  u = 2 Lambda d for n = 1). Every change of group after the first costs it at least n mu d of moves.
- A chain wholly in the other group pays b + u' with u' = Lambda (2 d - 1) (u' = u for n = 1), and moving
  the whole chain across costs n mu d = D u'. Over N intervals and R stays of the traffic, staying in
  either group or following every change gives OPT <= N b + min(N u' / 2 + D u' / 2, R D u').
- With x = N / (R D) >= 1 / D, eps = b / u' and r = u / u', the policy's cost over OPT's is at least
  (x (eps + r) + 1) / (x eps + min(x / 2, 1)) up to vanishing terms, smallest at x = max(2, 1 / D):
      (2 eps + 2 r + 1) / (2 eps + 1)     if D >= 1/2,
      (eps + r + D) / (eps + D)           otherwise          (``lower_bound_ratio``).
As d grows, eps -> 0, r -> 1 and D -> n rho / 2.
The metric matters: its two groups have no nodes in between. On graphs of unit links the best ratio against
a given adversary is computed by ``game.py`` (R26).
Weighted hops (``lower_bound_ratio_weighted``): the same adversary gives, as d grows,
1 + r max(2, (w_0 + w_n) Lambda / sum_j mu_j) with r = sigma / (w_0 + w_n), sigma the sum of the two
smallest weights: a chain partly in the traffic's group can now be cheaper than one wholly outside.


Theorem 2 (phases; ``PhaseTom`` on every metric space, every n and every volume profile)
----------------------------------------------------------------------------------------
A phase ends once its traffic reaches theta; then the chain moves to the optimum for the phase's summed
traffic (Eq. 1; with ``weigh_moves`` Eq. 8, i.e. including the move).

Potential. Choose a share pi_j in [0, 1] per function (``tune_pi`` searches; Eq. 1: 1/2) and let
    Phi(m, o) = sum_j mu_j { pi_j [c(m_1, o_j) + len_{<=j}(m)] + (1 - pi_j) [c(m_n, o_j) + len_{>=j}(m)] },
len_{<=j} and len_{>=j} the lengths of m from m_1 to m_j and from m_j to m_n. Let nu^L_j = min(w_0, ...,
w_{j-1}) and nu^R_j = min(w_j, ..., w_n) be the lightest weights between function j and the entry or the
exit, P_L = sum_j mu_j pi_j, P_R = sum_j mu_j (1 - pi_j), and for each hop h
psi_h = sum_{j>h} mu_j pi_j + sum_{j<=h} mu_j (1 - pi_j), so that Phi counts hop h of m psi_h times. Let
(``weighted_constants``; a weight may be 0, with 0 / 0 = 0 and x / 0 = inf)
    K = max(w_0 / P_L, w_n / P_R, max_h w_h / psi_h),     zeta = max_h K psi_h / w_h  (0 for n = 1),
    S = sum_j mu_j max(pi_j / nu^L_j, (1 - pi_j) / nu^R_j),     chi = S K,
    1 + lam = max(1, max_h (w_0 sum_{j>h} mu_j pi_j / P_L + w_n sum_{j<=h} mu_j (1 - pi_j) / P_R) / w_h).
Eq. 1 with pi = 1/2 has K = 2 / (n mu), chi = 1, lam = 0 and zeta = 1.

Lemmas, for all placements x, y, z and every interval t:
    (A) M(x, y) <= Phi(x, z) + Phi(y, z);              (B) Phi(x, y) <= Phi(x, z) + M(z, y);
    (C) Lambda_t Phi(x, y) <= S (C_t(x) + C_t(y));
    (D) C_t(x) <= C_t(y) + lam Hop_t(y) + Lambda_t K Phi(x, y);
    (E) C_t(x) <= C_t(y) + lam Hop_t(y) + 2 zeta Hop_t(x) + Lambda_t K M(x, y).
(A), (B): the triangle inequality; c(x_j, z_j) is at most each of the two brackets of Phi(x, z).
(C): Lambda_t [c(x_1, y_j) + len_{<=j}(x)] is at most the traffic's distance to x_1 and on along x to x_j,
plus the same for y; times nu^L_j that is at most the two chains' costs from the entry to function j. The
same holds towards the exit, and the two parts of a chain's cost are disjoint.
(D): K Phi(x, y) counts hop h of x at least w_h times, and K sum_j mu_j pi_j c(x_1, y_j) is at least w_0 c(x_1, y_1)
minus w_0 times the mean of len_{<=j}(y) with weights mu_j pi_j; likewise at the exit. What y's hops are charged
beyond their own cost is lam Hop_t(y).
(E): (D), (B) with z = x, and Phi(x, x) <= 2 sum_h psi_h c(x_h, x_{h+1}).

Phases. Take theta = 2 beta / K (``weighted_theta``; beta n mu for Eq. 1) and kappa = 1 + Lambda_max / theta, so a
phase's traffic T lies between theta and kappa theta. For one phase let m' be the placement during it and m the one
chosen at its end, s = serve(OPT), s_h its hop part and v = move(OPT), v_{<=t} and v_{>t} OPT's moves up to and after
interval t; X = Phi(m', OPT when the phase starts), Y = Phi(m, OPT when it ends), Y_t = Phi(m, o^t),
F(m) = sum_t C_t(m), and averages over t weigh interval t by Lambda_t / T.
 1. Serving: sum_t C_t(m') <= s + lam s_h + K T (X + average of v_{<=t})                    by (D), (B).
 2. Moving: M(m', m) + c_p Y <= X + v_{<=t} + (1 + c_p) Y_t + c_p v_{>t} for every t and any c_p >= 0   by (A), (B),
    and the average of Y_t is at most (S / T) (F(m) + s)                                    by (C).
 3. F(m) <= s + (lam + 2 zeta) s_h + K T v: m is at least as good for the phase's traffic as the
    placement of OPT in the phase with the least weighted hop length, whose hops cost at most s_h; (E).
With c_p = 1 + 2 beta kappa >= 1 + K T, X cancels: the phase's cost plus c_p (Y - X) is at most a s + b v,
    a = 1 + lam + chi (kappa + 1 / beta) (2 + lam + 2 zeta),     b = 1 + 2 beta kappa + chi (2 + 2 beta kappa)
(``phase_constants``). An unfinished last phase is covered by step 1. Summing,
    cost <= a serve(OPT) + b move(OPT) + c_p Phi(p^0, p^0)                                  (``phase_alpha``).
- Eq. 1: (1 + 4 kappa + 4 / beta, 3 + 4 beta kappa) for n >= 2 and (1 + 2 kappa + 2 / beta, 3 + 4 beta kappa)
  for n = 1. As intervals get short (kappa -> 1) the best beta gives 4 + sqrt(17) = 8.12 at (1 + sqrt(17)) / 4,
  and 3 + 2 sqrt(2) = 5.83 at 1 / sqrt(2) for n = 1 (7 at beta = 1/2, the phase length of Move-To-Min).
  With n rho = 2 per interval, kappa = 1 + 1 / (2 beta) and it is 9.90 (n = 1: 7.61) (``best_beta``).
- Weighted hops: for fixed n and moving costs within constant factors of each other, max(a, b) stays within a
  constant when all weights but at most one light one are within constant factors of each other, however light that
  one is. (Without the condition on the moving costs it is not bounded: w = (1, 1, eps, 1) and mu = (1, 1, delta)
  give chi >= min(1 / (2 eps), 1 / delta - 1 / 2) for every choice of shares.) It grows at least in proportion to how
  much heavier the heaviest hop is than the ends, chi >= max_h w_h / (w_0 + w_n), and faster with two or more hops much
  lighter than the heaviest weight: like H^2 for w = (1, 1, H, 1, 1), H^3 for (1, H, H^2, H, 1) and 1 / eps^2 for
  (1, eps, eps, 1). A light end together with one light hop, or two light ends, cost at most a factor in proportion to
  how light the end is. Theorems 4 and 5 and Proposition 5k grow more slowly or not at all, each on its own profiles.
- ``ShapePhase`` (Eq. 1, unit links) has the same constants. Only step 3 uses how m was chosen. The shape S(y) of
  ``reduction.py``'s Lemma 2 costs at most A(y) + B(y) + 2 (n - 1) T for the phase's traffic. Average it over
  y = o^1_j, OPT's functions in the phase's first interval: by Lemma 1 there, A_t(o^t_j) + B_t(o^t_j) <= C_t(o^t), so
  the average is at most s + (2 T / n) v / mu + 2 (n - 1) T <= s + K T v + 2 s_h, which is step 3.

Theorem 2b (``weigh_moves``). The same holds with rho_c = chi / (2 beta) < 1 and
    c_p = (1 + 2 beta kappa + rho_c) / (1 - rho_c),
    a = 1 + lam + (1 + c_p) rho_c (2 + lam + 2 zeta + zeta / beta),   b = c_p + (1 + c_p) chi (1 + 1 / (2 beta)):
now m minimizes F(y) + M(m', y), so F(m) <= F(o*) + M(m', o*) for the placement o* of step 3, where
M(m', o*) <= X + v + Phi(o*, o*) and Phi(o*, o*) <= (zeta / beta) s_h; so step 3 gains X + v + (zeta / beta) s_h, and
c_p is the least value for which X still cancels. For Eq. 1 this is (21, 19) at beta = kappa = 1 for n >= 2, (9, 19)
for n = 1, and for every n 16.5 at the best beta (1.56) as kappa -> 1. The condition beta > chi / 2 is needed for
Eq. 1: with beta <= 1/2, staying can look at least as cheap as moving after every phase, and the ratio is unbounded
(on ``two_groups``).

What the rules can be forced to (Eq. 1, every n; groups of n nodes at distance d, d large, short intervals; an
interval's traffic starts and ends at one node, so a unit of it costs a chain 2 d per group crossed)
- Phase TOM with a waiting optimum: three groups in a row. In each phase theta / 2 of traffic is in the middle and
  slightly more than theta / 2 at the end where the chain is not, so every phase ends with a move from one end to the
  other. A phase costs the chain 3 theta d + 2 n mu d and a chain that waits in the middle theta d: ratio
  3 + 2 / beta.
- Phase TOM with an optimum that follows: two groups. The traffic changes group every 2 theta, half a phase out of
  step, so every other phase is split and leaves the chain behind. A stay costs the chain 3 theta d + n mu d and the
  optimum one move, n mu d: ratio 3 beta + 1.
  So phase TOM's ratio is at least max(3 + 2 / beta, 3 beta + 1) >= 2 + sqrt(7) = 4.65 for every beta. At beta = 1
  it lies between 5 and Theorem 2's 9; for n = 1 and beta <= 1 / sqrt(2) it is exactly 3 + 2 / beta.
- ``Lazy``: three groups, each d from the others. The traffic is in the optimum's group until the next interval there
  would make the chain move; that interval's traffic is in the third group, and so is the chain's next placement. A
  round costs the chain n mu d of lost serving cost and n mu d for the move, the optimum 2 Lambda d: the ratio tends to
  n rho, and no constant bounds it. ``Guarded`` with phase TOM as the fallback does (Theorem 3).


Theorem 3 (forecasts)
---------------------
(i) ``FollowPredictions`` with predicted placements q^t costs at most cost(o) + eta for every offline
sequence o from the same start, where (``action_error``)
    eta = sum_t sum_j pull_{t,j} c(q^t_j, o^t_j) + 2 sum_i M(q^{t_i}, o^{t_i}) - M(q^{t_k}, o^{t_k}),
t_1 < ... < t_k are the intervals before which q moves, and pull_{t,j} is the rate at which C_t can change per
unit of distance that function j moves (``pulls``; 2 Lambda_t for Eq. 1). The first sum bounds how much
more q pays for serving than o; q's move at t_i is at most M(q^{t_{i-1}}, o^{t_{i-1}}) + o's moves in between +
M(o^{t_i}, q^{t_i}). Splitting an epoch into intervals leaves eta unchanged.
(ii) ``Guarded`` runs two policies side by side, F (``follow``) and R (``fallback``), and follows F first. Let F'_t
and R'_t be their costs through interval t minus floor_t, the sum of an observable floor per interval (at most
min_p C_t(p); 0 is allowed). It switches to R once F'_t > R'_t / eps + gamma and back to F once F'_t <= R'_t / eps. If
one interval adds at most c' to F' or R' and moving between two placements costs at most Delta (``guard_bounds``),
then after the last interval T
    cost <= floor_T + (1 + eps + 2 Delta / gamma) F'_T + c'                   (no c' if it never switches),
    cost <= floor_T + (1 + 1 / eps + 2 Delta / (eps gamma)) R'_T + gamma + c' + Delta.
Each switch costs at most Delta beyond the followed policy's own costs. While on F, F' grows by more than
gamma before a switch to R, so there are at most F'_T / gamma switches each way; before the last interval on R,
R' < eps F', so all intervals on R cost at most eps F'_T + c'. While on R, R' grows by at least eps gamma before
the switch back, and before the last interval on F, F' <= R' / eps + gamma.
(iii) With F = ``FollowPredictions``, eta taken against an offline optimum o, eps <= 1 and no restarts, a guard with
gamma >= Delta + eta never leaves F and costs at most OPT + eta: for every t, F'_t <= R'_t + Delta + eta, since o
could otherwise be improved by following R up to t and joining o afterwards. With restarts gamma >= 2 Delta + eta is
enough. (i) does not hold for a round by itself, since F may still have to make a move that o made earlier. Let the
round start after interval a and let s <= a be the last interval before which q moved (0 if none). Going from o^s to
q^s, waiting there until the round starts, following R up to t and joining o again cannot be cheaper than o, so o's
cost over (s, t] is at most M(o^s, q^s) + sum_{s<u<=a} C_u(q^s) + 2 Delta + R(a, t]; bounding F(a, t] as in (i) then
gives F(a, t] <= R(a, t] + 2 Delta + eta. In general the guarantee is a factor 1 + eps + 2 Delta / gamma from OPT +
eta and 1 + 1 / eps + 2 Delta / (eps gamma) from R's own bound (Theorem 2 for ``PhaseTom``), plus the constants above.
The default gamma = span_0 + 3 Delta, span_0 a bound on how much two placements' costs differ in the interval that
sets gamma (see ``Guarded``), makes 2 Delta / gamma at most 2/3: at eps = 1 both factors are at most 2.67. A larger
gamma lowers them towards 1 + eps and 1 + 1 / eps and raises the constant gamma, below which the guard cannot act.
(iv) With restarts (``rounds`` = K), a round ends once F' and R' have each cost at least K gamma since it began, and
the next one starts on F with both counts at zero. (ii) holds in every round for the round's own costs, and returning
to F costs at most Delta, so over N rounds the cost is at most floor_T + the sum over rounds of the smaller of (ii)'s
two bounds without their floors + (N - 1) Delta (``round_bound``).


Theorem 4 (one page; ``PageLift`` with theta = ``page_theta``, unit links)
------------------------------------------------------------------------
Write M = sum_j mu_j, W = w_1 + ... + w_{n-1} and F_t = A_t + B_t, the cost of one page with entry weight w_0
and exit weight w_n. Let r_j = min(1, min_{h<j} w_h / w_0, min_{h>=j} w_h / w_n), h over the hops 1..n-1
(``lift_shares``), and R = sum_j (mu_j / M) / r_j (``lift_ratio``). R = 1 for a heavy interior, i.e. when every
hop is at least as heavy as both ends (``heavy_interior``).
- Lemma 1w. C_t(p) >= r_j F_t(p_j) for every j, by the Lipschitz constants of A_t and B_t and the hops on either side
  of j; and C_t(p) >= Lambda_t W, distinct nodes being at least a link apart. So the page that moves at M per link and
  follows p_j with probability mu_j / M serves for at most R times the chain's cost on average and moves for as much.
- The page runs phase TOM for one function with moving cost ell M, ell >= 1 as given under Moving: by Theorem 2
  (chi = 1, lam = zeta = 0), serve(page) + ell move(page) <= a_1 serve(X) + ell b_1 move(X) + const for every page
  sequence X, with (a_1, b_1) = (1 + 2 kappa + 2 / beta, 3 + 4 beta kappa). The chain sits on the shape S(y) of an
  anchor y, S_1(y) = y, that jumps to the page once it is n or more away, so it is never more than n - 1 behind. BFS
  shapes (``reduction.shape``) or ``reduction.path_shape``'s paths of unit hops both serve.
- Serving: C_t(S(y)) <= F_t(x) + Lambda_t omega(y) for the page at x, omega(y) = w_0 (n - 1) + w_n (n - 1 +
  c(y, S_n(y))) + sum_h w_h c(S_h(y), S_{h+1}(y)). Let omega = max_y omega(y) / W. For a heavy interior
  omega <= 3 + eta, eta the largest weighted hop length of a shape over W; it is large when an end is heavy against W.
- Moving: every jump covers at least n and function j lies within d_j = max_y c(y, S_j(y)) of the anchor, so the
  chain moves at most ell = 1 + 2 sum_j mu_j d_j / (n M) times as much as the page; ell <= 3 - 2 / n.
With X the page that follows o_j with probability mu_j / M, this gives
    cost <= max(a_1 R + omega, ell b_1) OPT + const                             (``page_lift_bound``),
const = ell b_1 M max_j c(p^0_1, p^0_j) when the chain starts on S(p^0_1). For a heavy interior neither term grows with
how much heavier the interior is than the ends. Any c_1-competitive page policy of model (a) may take phase TOM's
place, with max(c_1 R + omega, ell c_1).


Theorem 5 (two pages; ``SplitLift`` with ``split_theta``, unit links)
-------------------------------------------------------------------
Split the chain at hop h into functions 1..h (moving cost M_L) and h + 1..n (M_R). Write c_L = 1 + w_h / w_0,
c_R = 1 + w_h / w_n, W as above and G_t = sum_f lambda_f c(s_f, t_f) over the flows.
- Pages. With ell_L and ell_R >= 1 as given under Moving, the left page costs c_L A_t and runs phase TOM with moving
  cost ell_L M_L (threshold 2 beta_L ell_L M_L / (w_0 + w_h)), the right page c_R B_t with ell_R M_R. By Theorem 2 each
  pays serve + ell move <= a_1 serve(X) + ell b_1 move(X) + const against every sequence X of its own page, with its own
  beta and kappa; (a_L, b_L) and (a_R, b_R) are the two pairs (a_1, b_1).
- Chains. An anchor jumps to its page once the page is tau_L (tau_R) or more away. The chain sits on T(y_L, y_R)
  (``reduction.split_table``): the left group on a path of unit hops from y_L, the right one on a path that ends at
  y_R; where the paths meet, the group that costs more to move (on a tie the left one) keeps its path and the other is
  placed near its anchor.
- Serving. The split hop is at most c(x_h, y_L) + c(y_L, y_R) + c(y_R, x_{h+1}) long, and through each flow's ends
  Lambda_t w_h c(y_L, y_R) <= (w_h / w_0) A_t(y_L) + w_h G_t + (w_h / w_n) B_t(y_R). With the anchors' lag,
      C_t(T(y)) <= c_L A_t(z_L) + c_R B_t(z_R) + w_h G_t
                   + Lambda_t [nu(y) + c_L w_0 (tau_L - 1) + c_R w_n (tau_R - 1)]          for the pages at z_L, z_R,
  nu(y) the chain's cost per unit of traffic from y_L to y_R with the split hop replaced by its two detours
  (``reduction.split_offsets``). Every chain costs at least Lambda_t W and at least min_i w_i G_t, so the last two terms
  are at most g + omega times OPT's serving cost, g = w_h / min_i w_i and
  omega = (max_y nu(y) + c_L w_0 (tau_L - 1) + c_R w_n (tau_R - 1)) / W.
- Moving. A jump of delta >= tau_L (tau_R) moves the chain by at most ell_L M_L delta (ell_R M_R delta), ell_L and
  ell_R >= 1 read off the table (``split_constants``).
- Followers. The left page that follows o_j (j <= h) with probability mu_j / M_L serves for at most c_L R_L P^L_t on
  average, P^L_t OPT's cost from the entry to function h, R_L = sum_{j<=h} (mu_j / M_L) / r^L_j and
  r^L_j = min(1, min_{0<i<j} w_i / w_0) (``split_shares``), and moves as much as OPT moves the left group; likewise on
  the right. P^L_t + P^R_t is at most OPT's serving cost: the split hop is in neither.
So cost <= max(max(a_L c_L R_L, a_R c_R R_R) + g + omega, ell_L b_L, ell_R b_R) OPT + const (``split_lift_bound``;
``best_split`` chooses h, tau and beta). For fixed n the bound stays below a constant, however light the split hop and
however heavy the groups, if the split hop is the lightest of all n + 1 weights, no end is heavier than the hops
inside its group, and each end is at most a constant times W: then g = 1, R_L = R_R = 1, c_L and c_R <= 2 and omega is
bounded. The last condition is automatic for a group of two functions or more and fails for (1, eps, 1), where omega
grows like 1 / eps.

Proposition 5k (several light hops; ``MultiSplitLift``, unit links)
-----------------------------------------------------------------
Split at hops h_1 < ... < h_k, k >= 2, into blocks B_0, ..., B_k with moving costs M_r. Page r serves its block's own
entry and exit weights (``reduction.split_blocks``): (w_0 + w_{h_1}, 0) for B_0, (w_{h_r}, w_{h_{r+1}}) for 0 < r < k
and (0, w_n + w_{h_k}) for B_k; it runs phase TOM with moving cost ell_r M_r (ell_r below) and its own beta and kappa,
which give (a_r, b_r) as in Theorem 5, and its anchor jumps to the page once the two are tau_r or more apart. In
decreasing order of M_r each block takes a path from its anchor, or, where that is taken, the best free nodes within
n - 1 of it (``reduction.multi_split_place``).
- Split hop h_r is bounded through the flows' ends: h_1 through the sources, h_k through the destinations, and an inner
  one by b(y_{r-1}) + G_t + a(y_r), a and b the traffic's distance from the sources and to the destinations. Every term
  is in a page's cost except G_t, so g = (w_{h_2} + ... + w_{h_{k-1}}) / min_i w_i.
- The follower of page r serves for at most R_r = sum_{j in B_r} (mu_j / M_r) max(entry weight / nu^L_j, exit weight /
  nu^R_j) times OPT's serving cost.
- omega W = 2 (n - 1) times the summed weights of the hops inside blocks
  + sum_r (entry + exit weight of page r) (n + tau_r - 2).
- ell_r = 1 + (2 (n - 1) / tau_r) (1 + (M_u summed over the blocks placed after B_r) / M_r).
So cost <= max(max(a_0 R_0, a_k R_k) + sum_{0<r<k} a_r R_r + g + omega, max_r ell_r b_r) OPT + const
(``multi_split_bound``): only the first and the last page see disjoint parts of OPT's cost. For fixed n it stays below
a constant, however light the split hops and however heavy the blocks, if no split hop is heavier than any weight that
is not split, the inner ones h_2, ..., h_{k-1} (none for k = 2) are at most a constant times the lightest weight, no
end is heavier than the hops inside its own block, and each end is at most a constant times W. If one of these
conditions fails, g, an R_r or omega can grow with the ratio of the weights that it compares.
"""

from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from .instance import ChainInstance
from .online import Policy, chain_cost, move_cost, total_mu
from .reduction import split_blocks, split_offsets, split_table


# Theorem 1: the two-group network and its adversary.

def groups(count: int, n: int, d: float) -> np.ndarray:
    """Distances between ``count`` groups of n nodes each: 1 inside a group, d >= 1 between groups (a metric)."""
    of = np.repeat(np.arange(count), n)
    D = np.where(of[:, None] == of[None, :], 1.0, float(d))
    np.fill_diagonal(D, 0.0)
    return D


def two_groups(n: int, d: float) -> np.ndarray:
    """Theorem 1's network: two groups of n nodes, d apart."""
    return groups(2, n, d)


def two_group_interval(D: np.ndarray, n: int, group: int, lam: float, weights=None) -> ChainInstance:
    """All traffic (rate lam) starts and ends at the first node of ``group``."""
    hub = 0 if group == 0 else n
    w = None if weights is None else np.asarray(weights, dtype=float)
    w0, wn = (1.0, 1.0) if w is None else (w[0], w[n])
    return ChainInstance(D=D, A=w0 * lam * D[hub], B=wn * lam * D[hub], total_rate=lam, n=n,
                         candidates=np.arange(2 * n), weights=w)


def against_two_groups(policy: Policy, n: int, lam: float, intervals: int, weights=None) -> dict:
    """Theorem 1's adversary for ``intervals`` intervals against a policy on ``two_groups``: the policy's costs, the
    number of stays of the traffic (``runs``) and of those that ended (``completed``), and the instances, ready for the
    exact offline optimum."""
    D = policy.D
    sides = [two_group_interval(D, n, g, lam, weights) for g in (0, 1)]
    group, runs, completed = 1, 1, 0
    serve = move = 0.0
    epochs = []
    previous = np.array(policy.cur)
    for _ in range(intervals):
        p = np.array(policy.place())
        if all((v < n) == (group == 0) for v in p):
            group, runs, completed = 1 - group, runs + 1, completed + 1
        inst = sides[group]
        move += move_cost(policy.mu, D, previous, p)
        serve += chain_cost(inst.A, inst.B, inst.hop_rates, D, p)
        epochs.append(inst)
        previous = p
        policy.observe(inst)
    return dict(serve=serve, move=move, runs=runs, completed=completed, intervals=epochs)


def lower_bound_ratio(n: int, d: float, rho: float) -> float:
    """Theorem 1's bound for chains of n functions at group distance d and rho = mu / Lambda."""
    b, u, u2 = (float(n), 2.0 * (d - 1.0), 2.0 * d - 1.0) if n >= 2 else (0.0, 2.0 * d, 2.0 * d)
    return _theorem_1(b, u, u2, n * rho * d)


def two_group_costs(n: int, d: float, w) -> tuple[float, float, float]:
    """On ``two_groups(n, d)`` with all traffic (rate 1) at the first node of group 0: the least cost
    b of a chain wholly in group 0, and the least extra cost u of a chain not wholly in it and u' of a
    chain wholly in group 1 (by enumeration)."""
    D = two_groups(n, d)
    inst = two_group_interval(D, n, 0, 1.0, w)
    best_in, best_out, best_other = np.inf, np.inf, np.inf
    for p in itertools.permutations(range(2 * n), n):
        c = chain_cost(inst.A, inst.B, inst.hop_rates, D, p)
        if all(v < n for v in p):
            best_in = min(best_in, c)
        else:
            best_out = min(best_out, c)
            if all(v >= n for v in p):
                best_other = min(best_other, c)
    return best_in, best_out - best_in, best_other - best_in


def lower_bound_ratio_weighted(w, mu, d: float, lam: float = 1.0) -> float:
    """Theorem 1's bound with weighted hops and one moving cost per function."""
    n = len(w) - 1
    b, u, u2 = (lam * x for x in two_group_costs(n, d, w))
    return _theorem_1(b, u, u2, total_mu(mu, n) * d)


def _theorem_1(b: float, u: float, u2: float, crossing: float) -> float:
    eps, r, Dn = b / u2, u / u2, crossing / u2
    return (2 * eps + 2 * r + 1) / (2 * eps + 1) if Dn >= 0.5 else (eps + r + Dn) / (eps + Dn)


# Theorem 2: phases.

def end_bottlenecks(w) -> tuple[np.ndarray, np.ndarray]:
    """nu^L_j = min(w_0, ..., w_{j-1}) and nu^R_j = min(w_j, ..., w_n) for functions j = 1..n: the lightest
    weight between the function and the entry, and between it and the exit."""
    w = np.asarray(w, dtype=float)
    return np.minimum.accumulate(w[:-1]), np.minimum.accumulate(w[::-1])[::-1][1:]


def _ratio(num, den) -> np.ndarray:
    """num / den for num, den >= 0, with 0 / 0 = 0 and x / 0 = inf."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.greater(num, 0.0), np.divide(num, den), 0.0)


def weighted_constants(w, mu, pi=None) -> dict:
    """Theorem 2's K, S, lam, zeta and chi = S K for the volume profile w = (w_0, ..., w_n), moving costs
    mu (one per function, or one for all) and shares ``pi`` (default nu^L_j / (nu^L_j + nu^R_j), which is
    1/2 for Eq. 1)."""
    w = np.asarray(w, dtype=float)
    n = len(w) - 1
    mu = np.broadcast_to(np.asarray(mu, dtype=float), (n,))
    nu_l, nu_r = end_bottlenecks(w)
    if pi is None:
        both = nu_l + nu_r
        pi = np.where(both > 0, nu_l / np.where(both > 0, both, 1.0), 0.5)
    pi = np.broadcast_to(np.asarray(pi, dtype=float), (n,)).copy()
    left, right = mu * pi, mu * (1.0 - pi)
    after, before = np.cumsum(left[::-1])[::-1][1:], np.cumsum(right)[:-1]     # per hop: sums over j > h, j <= h
    p_l, p_r, psi, hops = left.sum(), right.sum(), after + before, w[1:n]
    K = float(max(_ratio(w[0], p_l), _ratio(w[n], p_r), _ratio(hops, psi).max(initial=0.0)))
    S = float((mu * np.maximum(_ratio(pi, nu_l), _ratio(1.0 - pi, nu_r))).sum())
    carried = _ratio(w[0] * _ratio(after, p_l) + w[n] * _ratio(before, p_r), hops)
    zeta = float((K * _ratio(psi, hops)).max(initial=0.0)) if np.isfinite(K) else np.inf
    return dict(K=K, S=S, lam=float(max(0.0, carried.max(initial=1.0) - 1.0)), zeta=zeta, chi=S * K, pi=pi)


def weighted_theta(beta: float, K: float) -> float:
    """Theorem 2's phase length 2 beta / K (beta n mu for Eq. 1)."""
    return 2.0 * beta / K


def potential_scale(beta, kappa, chi: float = 1.0, weigh_moves: bool = False):
    """Theorem 2's c_p (2b's with ``weigh_moves``, which needs beta > chi / 2)."""
    if not weigh_moves:
        return 1.0 + 2.0 * beta * kappa
    rho_c = chi / (2.0 * beta)
    if np.any(rho_c >= 1.0):
        raise ValueError("weigh_moves requires beta > chi / 2 for a finite competitive ratio")
    return (1.0 + 2.0 * beta * kappa + rho_c) / (1.0 - rho_c)


def phase_constants(beta, kappa, chi: float = 1.0, lam: float = 0.0, zeta: float = 1.0, weigh_moves: bool = False):
    """Theorem 2's (a, b), or 2b's with ``weigh_moves``. The defaults are Eq. 1 for n >= 2; zeta = 0 is n = 1."""
    cp = potential_scale(beta, kappa, chi, weigh_moves)
    if not weigh_moves:
        return 1.0 + lam + chi * (kappa + 1.0 / beta) * (2.0 + lam + 2.0 * zeta), cp + chi * (1.0 + cp)
    a = 1.0 + lam + (1.0 + cp) * chi / (2.0 * beta) * (2.0 + lam + 2.0 * zeta + zeta / beta)
    return a, cp + (1.0 + cp) * chi * (1.0 + 1.0 / (2.0 * beta))


def best_beta(chi: float = 1.0, lam: float = 0.0, zeta: float = 1.0, load: float = 0.0,
              weigh_moves: bool = False) -> tuple[float, float]:
    """The beta with the least max(a, b), and that value. ``load`` = Lambda_max K / 2 (1 / (n rho) for Eq. 1)
    sets kappa = 1 + load / beta; 0 is the limit of short intervals."""
    def value(beta):
        return np.maximum(*phase_constants(beta, 1.0 + load / beta, chi, lam, zeta, weigh_moves))

    if not weigh_moves:            # a falls in beta and b rises; they meet at the root of a quadratic
        c = chi * (2.0 + lam + 2.0 * zeta)
        p, q = 2.0 * (1.0 + chi), 2.0 * load + 2.0 * chi * (1.0 + load) - lam - c
        beta = (np.sqrt(q * q + 4.0 * p * c * (1.0 + load)) - q) / (2.0 * p)
        return float(beta), float(value(beta))
    low, high = 0.5 * chi * (1.0 + 1e-6), 50.0 * (1.0 + chi)
    for _ in range(8):             # max(a, b) falls, then rises
        beta = np.geomspace(low, high, 101)
        k = int(np.argmin(value(beta)))
        low, high = beta[max(k - 1, 0)], beta[min(k + 1, 100)]
    return float(beta[k]), float(value(beta[k]))


def tune_pi(w, mu, beta: float | None = None) -> dict:
    """The shares pi with the least max(a, b) found as kappa -> 1, at the given ``beta`` or the best one: a
    simplex search on the log-odds of pi from the default shares and from every split of the chain into
    functions tied to the entry and to the exit. Returns ``weighted_constants`` with beta, a and b. The weights
    must be positive."""
    n = len(w) - 1
    if min(w) <= 0:
        raise ValueError("tune_pi needs positive weights")
    mu = np.broadcast_to(np.asarray(mu, dtype=float), (n,))
    # pi is scale-free in mu
    x = _tuned_shares(tuple(float(v) for v in w), tuple(float(v) for v in mu / mu.mean()), beta)
    return _phase_bound(w, mu, x, beta)


def _phase_bound(w, mu, x, beta) -> dict:
    """``weighted_constants`` for the shares with log-odds ``x``, with beta (the best one if None), a and b."""
    c = weighted_constants(w, mu, 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))
    c["beta"] = best_beta(c["chi"], c["lam"], c["zeta"])[0] if beta is None else beta
    c["a"], c["b"] = phase_constants(c["beta"], 1.0, c["chi"], c["lam"], c["zeta"])
    return c


@lru_cache(maxsize=256)
def _tuned_shares(w: tuple, mu: tuple, beta: float | None) -> np.ndarray:
    """``tune_pi``'s search: a coarse one from every start, then a fine one from the best two."""
    def score(x):
        c = _phase_bound(w, mu, x, beta)
        return min(max(c["a"], c["b"]), 1e300)

    def search(x, tol):
        old, new = np.inf, score(x)
        while new < old * (1.0 - 10.0 * tol):              # restart the simplex until it stops helping
            old = new
            found = minimize(score, x, method="Nelder-Mead", options=dict(
                initial_simplex=np.vstack([x, x + 1.5 * np.eye(n)]), xatol=100.0 * tol, fatol=tol * old, maxiter=400))
            x, new = found.x, float(found.fun)
        return new, x

    n = len(mu)
    default = np.clip(weighted_constants(w, mu)["pi"], 1e-9, 1.0 - 1e-9)
    starts = [np.log(default / (1.0 - default))] + [np.where(np.arange(n) < h, size, -size)
                                                    for h in range(1, n) for size in (2.0, 6.0, 12.0)]
    coarse = sorted((search(x, 1e-3) for x in starts), key=lambda found: found[0])
    return min((search(x, 1e-7) for _, x in coarse[:2]), key=lambda found: found[0])[1]


def potential(D: np.ndarray, m, o, mu, pi=0.5) -> float:
    """Theorem 2's Phi(m, o)."""
    m, o = np.asarray(m, dtype=np.int64), np.asarray(o, dtype=np.int64)
    upto = np.concatenate(([0.0], np.cumsum(D[m[:-1], m[1:]])))          # length of m from m_1 to m_j
    pi = np.asarray(pi, dtype=float)
    return float((mu * (pi * (D[m[0], o] + upto) + (1.0 - pi) * (D[m[-1], o] + upto[-1] - upto))).sum())


def phase_alpha(beta: float, kappa: float, D: np.ndarray, start, mu, pi=0.5, chi: float = 1.0,
                weigh_moves: bool = False) -> float:
    """Theorem 2's constant c_p Phi(p^0, p^0)."""
    return float(potential_scale(beta, kappa, chi, weigh_moves)) * potential(D, start, start, mu, pi)


# Theorem 3: forecasts.

def pulls(inst: ChainInstance) -> np.ndarray:
    """Per function, the rate at which its serving cost can change per unit of distance it moves: the
    entry rate (first function), the exit rate (last) and the rates of its adjacent hops."""
    n = inst.n
    w = np.ones(n + 1) if inst.weights is None else np.asarray(inst.weights, dtype=float)
    out = np.zeros(n)
    out[0] += inst.total_rate * w[0]
    out[n - 1] += inst.total_rate * w[n]
    hops = np.broadcast_to(np.asarray(inst.hop_rates, dtype=float), (n - 1,))
    out[:-1] += hops
    out[1:] += hops
    return out


def action_error(predicted, path, intervals: list[ChainInstance], mu, D: np.ndarray, start=None) -> float:
    """Theorem 3 (i)'s eta: how far the predicted placements are from the offline sequence ``path``, weighed
    by how much each can cost. ``start`` is where both begin (default: the first prediction)."""
    dist = [D[np.asarray(q, dtype=np.int64), np.asarray(o, dtype=np.int64)] for q, o in zip(predicted, path)]
    serve = sum(float((pulls(inst) * d).sum()) for inst, d in zip(intervals, dist))
    previous = [tuple(predicted[0] if start is None else start)] + [tuple(q) for q in predicted[:-1]]
    at_moves = [float((np.asarray(mu, dtype=float) * d).sum())
                for d, p, q in zip(dist, previous, predicted) if tuple(q) != p]
    return serve + (2.0 * sum(at_moves) - at_moves[-1] if at_moves else 0.0)


def guard_bounds(eps: float, gamma: float, c: float, delta: float, F: float, R: float) -> tuple[float, float]:
    """Theorem 3 (ii)'s two bounds on the cost above the floors, in terms of F' and of R'."""
    to_F = (1.0 + eps + 2.0 * delta / gamma) * F + c * min(1.0, F / gamma)      # no switch before F' > gamma
    to_R = (1.0 + 1.0 / eps + 2.0 * delta / (eps * gamma)) * R + gamma + c + delta
    return to_F, to_R


def round_bound(eps: float, gamma: float, c: float, delta: float, rounds) -> float:
    """Theorem 3 (iv)'s bound on the cost above the floors, from every round's costs (F', R'), the unfinished last
    one's included."""
    return sum(min(guard_bounds(eps, gamma, c, delta, F, R)) for F, R in rounds) + (len(rounds) - 1) * delta


# Theorems 4 and 5 and Proposition 5k: pages.

def lift_beta(R: float, extra: float, ell: float) -> float:
    """The beta with the least max(a_1 R + extra, ell b_1) as kappa -> 1: a_1 = 3 + 2 / beta falls in beta and
    b_1 = 3 + 4 beta rises, so the two meet at the root of a quadratic."""
    q = 3.0 * (ell - R) - extra
    return float((np.sqrt(q * q + 32.0 * ell * R) - q) / (8.0 * ell))


# Theorem 4: one page.

def heavy_interior(w) -> bool:
    """Every hop at least as heavy as both ends (true for n = 1): R = 1 in Theorem 4."""
    w = np.asarray(w, dtype=float)
    return bool(np.all(w[1:-1] >= max(w[0], w[-1]) - 1e-12))


def page_theta(w, mu, beta: float, ell: float = 1.0) -> float:
    """Theorem 4's phase length 2 beta ell M / (w_0 + w_n)."""
    return 2.0 * beta * ell * total_mu(mu, len(w) - 1) / (w[0] + w[-1])


def lift_constants(w, mu, shapes: np.ndarray, D: np.ndarray) -> dict:
    """Theorem 4's ell and omega for the shapes S(y) (rows of ``shapes``)."""
    w = np.asarray(w, dtype=float)
    n = len(w) - 1
    mus = np.broadcast_to(np.asarray(mu, dtype=float), (n,))
    depth = D[shapes[:, :1], shapes]                                    # (m, n): c(y, S_j(y))
    ell = 1.0 + 2.0 * float((mus * depth.max(axis=0)).sum()) / (n * float(mus.sum()))
    if n == 1:
        return dict(ell=ell, omega=0.0)
    hops = (w[1:n] * D[shapes[:, :-1], shapes[:, 1:]]).sum(axis=1)
    omega = w[0] * (n - 1) + w[n] * (n - 1 + depth[:, -1]) + hops
    return dict(ell=ell, omega=float(omega.max() / w[1:n].sum()))


def lift_shares(w) -> np.ndarray:
    """Theorem 4's r_j."""
    w = np.asarray(w, dtype=float)
    n = len(w) - 1
    return np.array([min([1.0, *(w[1:j] / w[0]), *(w[j:n] / w[n])]) for j in range(1, n + 1)])


def lift_ratio(w, mu) -> float:
    """Theorem 4's R = sum_j (mu_j / M) / r_j."""
    n = len(w) - 1
    return float((np.broadcast_to(np.asarray(mu, dtype=float), (n,)) / total_mu(mu, n) / lift_shares(w)).sum())


def page_lift_bound(w, mu, shapes: np.ndarray, D: np.ndarray, beta: float, kappa: float) -> float:
    """Theorem 4's competitive ratio max(a_1 R + omega, ell b_1)."""
    a1, b1 = phase_constants(beta, kappa, zeta=0.0)
    c = lift_constants(w, mu, shapes, D)
    return float(max(a1 * lift_ratio(w, mu) + c["omega"], c["ell"] * b1))


def page_beta(w, mu, shapes: np.ndarray, D: np.ndarray) -> float:
    """The beta with the least ``page_lift_bound`` as kappa -> 1."""
    c = lift_constants(w, mu, shapes, D)
    return lift_beta(lift_ratio(w, mu), c["omega"], c["ell"])


# Theorem 5: two pages.

def _pair(value) -> tuple[float, float]:
    return (float(value[0]), float(value[1])) if np.ndim(value) else (float(value), float(value))


def split_shares(w, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Theorem 5's r^L_j for functions j <= h and r^R_j for j > h."""
    w = np.asarray(w, dtype=float)
    n = len(w) - 1
    return (np.array([min([1.0, *(w[1:j] / w[0])]) for j in range(1, h + 1)]),
            np.array([min([1.0, *(w[j:n] / w[n])]) for j in range(h + 1, n + 1)]))


def split_constants(w, mu, h: int, table: np.ndarray, D: np.ndarray, tau=None) -> dict:
    """Theorem 5's constants for split hop h, the chains of ``table`` and anchors that jump once their page is
    tau = (tau_L, tau_R) or more away (default: each group's size)."""
    w = np.asarray(w, dtype=float)
    n, m = len(w) - 1, len(D)
    mus = np.broadcast_to(np.asarray(mu, dtype=float), (n,))
    ml, mr = float(mus[:h].sum()), float(mus[h:].sum())
    cl, cr = 1.0 + w[h] / w[0], 1.0 + w[h] / w[n]
    yl, yr = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    nu = split_offsets(w, h, D, table, yl, yr)
    tl, tr = (h, n - h) if tau is None else (int(tau[0]), int(tau[1]))
    omega = (float(nu.max()) + cl * w[0] * (tl - 1) + cr * w[n] * (tr - 1)) / float(w[1:n].sum())
    ell = []
    for side, (tau_k, mass) in enumerate(((tl, ml), (tr, mr))):
        far, worst = D >= tau_k, 1.0
        for k in range(m if far.any() else 0):           # if no jump of tau_k fits in the graph, the anchor stays
            X = table[:, k, :] if side == 0 else table[k, :, :]
            moved = (mus * D[X[:, None, :], X[None, :, :]]).sum(axis=2)
            worst = max(worst, float((moved[far] / (mass * D[far])).max()))
        ell.append(worst)
    rl, rr = split_shares(w, h)
    return dict(h=h, tau=(tl, tr), cL=cl, cR=cr, g=float(w[h] / w.min()), omega=omega, ell_L=ell[0], ell_R=ell[1],
                R_L=float((mus[:h] / ml / rl).sum()), R_R=float((mus[h:] / mr / rr).sum()), M_L=ml, M_R=mr)


def split_theta(w, mu, h: int, beta, ell=1.0) -> tuple[float, float]:
    """Theorem 5's phase lengths 2 beta_L ell_L M_L / (w_0 + w_h) and 2 beta_R ell_R M_R / (w_n + w_h)."""
    w = np.asarray(w, dtype=float)
    n = len(w) - 1
    mus = np.broadcast_to(np.asarray(mu, dtype=float), (n,))
    (beta_l, beta_r), (ell_l, ell_r) = _pair(beta), _pair(ell)
    return (2.0 * beta_l * ell_l * float(mus[:h].sum()) / (w[0] + w[h]),
            2.0 * beta_r * ell_r * float(mus[h:].sum()) / (w[n] + w[h]))


def _split_ratio(c: dict, beta, kappa) -> float:
    """Theorem 5's ratio from ``split_constants``: over both sides, the larger of a c R + g + omega and ell b."""
    ratio = 0.0
    for side, b, k in zip("LR", beta, kappa):
        a1, b1 = phase_constants(b, k, zeta=0.0)
        ratio = max(ratio, a1 * c["c" + side] * c["R_" + side] + c["g"] + c["omega"], c["ell_" + side] * b1)
    return float(ratio)


def split_lift_bound(w, mu, h: int, table: np.ndarray, D: np.ndarray, beta, kappa, tau=None) -> float:
    """Theorem 5's competitive ratio; ``beta`` and ``kappa`` may be (left, right) pairs."""
    return _split_ratio(split_constants(w, mu, h, table, D, tau), _pair(beta), _pair(kappa))


def best_split(w, mu, D: np.ndarray) -> dict:
    """The split hop h, thresholds tau (each from the group's size to n) and (beta_L, beta_R) with the least
    ``split_lift_bound`` as kappa -> 1, with the bound, the table and the constants."""
    n = len(w) - 1
    best = dict(bound=np.inf)
    for h in range(1, n):
        table = split_table(D, w, h, mu)
        for tau in itertools.product(range(h, n + 1), range(n - h, n + 1)):
            c = split_constants(w, mu, h, table, D, tau)
            beta = tuple(lift_beta(c["c" + s] * c["R_" + s], c["g"] + c["omega"], c["ell_" + s]) for s in "LR")
            bound = _split_ratio(c, beta, (1.0, 1.0))
            if bound < best["bound"] * (1.0 - 1e-12):          # equal choices: the first one, whatever the rounding
                best = dict(bound=bound, h=h, tau=tau, beta=beta, table=table, constants=c)
    return best


# Proposition 5k: several light hops.

def multi_split_constants(w, mu, splits, tau=None) -> dict:
    """Proposition 5k's constants for split hops ``splits`` and jump thresholds ``tau`` (default n); for a single
    split hop, g is Theorem 5's."""
    w = np.asarray(w, dtype=float)
    n = len(w) - 1
    splits, blocks, page_w = split_blocks(w, splits)
    mus = np.broadcast_to(np.asarray(mu, dtype=float), (n,))
    M = [float(mus[B].sum()) for B in blocks]
    order = sorted(range(len(blocks)), key=lambda r: (-M[r], r))
    tau = (n,) * len(blocks) if tau is None else tuple(int(x) for x in tau)
    left, right = end_bottlenecks(w)
    R = [float((mus[B] / M[r] * np.maximum(_ratio(wl, left[B]), _ratio(wr, right[B]))).sum())
         for r, (B, (wl, wr)) in enumerate(zip(blocks, page_w))]
    ell = [1.0 + 2.0 * (n - 1) / tau[r] * (1.0 + sum(M[u] for u in order[order.index(r) + 1:]) / M[r])
           for r in range(len(blocks))]
    inside = float(sum(w[h] for h in range(1, n) if h not in splits))
    omega = (2.0 * (n - 1) * inside
             + sum((wl + wr) * (n + tau[r] - 2) for r, (wl, wr) in enumerate(page_w))) / w[1:n].sum()
    g = float((w[splits[0]] if len(splits) == 1 else w[list(splits[1:-1])].sum()) / w.min())
    return dict(splits=splits, blocks=blocks, page_w=page_w, M=M, R=R, g=g, omega=float(omega), ell=ell, tau=tau)


def multi_split_theta(w, mu, splits, beta, ell) -> tuple[float, ...]:
    """Proposition 5k's phase lengths 2 beta_r ell_r M_r / (entry + exit weight of page r)."""
    c = multi_split_constants(w, mu, splits)
    beta, ell = (np.broadcast_to(np.asarray(x, dtype=float), (len(c["M"]),)) for x in (beta, ell))
    return tuple(2.0 * float(b * e) * M / (wl + wr) for b, e, M, (wl, wr) in zip(beta, ell, c["M"], c["page_w"]))


def multi_split_bound(w, mu, splits, beta, kappa=1.0, tau=None) -> float:
    """Proposition 5k's competitive ratio; ``beta`` and ``kappa`` may be one value or one per block."""
    c = multi_split_constants(w, mu, splits, tau)
    blocks = len(c["M"])
    beta, kappa = (np.broadcast_to(np.asarray(x, dtype=float), (blocks,)) for x in (beta, kappa))
    a, b = phase_constants(beta, kappa, zeta=0.0)
    served = a * np.array(c["R"])
    return float(max(max(served[0], served[-1]) + served[1:-1].sum() + c["g"] + c["omega"],
                     (np.array(c["ell"]) * b).max()))
