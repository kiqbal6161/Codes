%% Assignment 1: numerical experiments for the Girsanov theorem report, MATLAB version
% Experiments 1 and 2 of girsanov_experiments.py (the filtering experiment is left out):
%   1. constant drift removal: E[Z_T] = 1 and X_t = W_t + mu t is a Q-Brownian motion
%   2. Girsanov as importance sampling for the rare event P(W_T > a)
% Base MATLAB only (no toolboxes). Writes PNGs to ../figures and prints the numbers.
% Random numbers differ from Python, so results agree only up to Monte Carlo error.
clear; clc; close all;
rng(2026);

here = fileparts(mfilename('fullpath'));
if isempty(here), here = pwd; end
figdir = fullfile(here, '..', 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

fprintf('=== Experiment 1 ===\n');
experiment1(figdir);
fprintf('\n=== Experiment 2 ===\n');
experiment2(figdir);


%% ------------------------------------------------------------------------
% Experiment 1: removing a constant drift
% X_t = mu t + W_t under P. Take theta = mu, Z_T = exp(-mu W_T - mu^2 T / 2).
% Under Q (dQ = Z_T dP) the process X_t should be a Q-Brownian motion.
% -------------------------------------------------------------------------
function experiment1(figdir)
mu = 0.8; T = 1.0; n_paths = 200000; n_steps = 200;
dt = T / n_steps;
t = dt * (1:n_steps);
W = cumsum(sqrt(dt) * randn(n_paths, n_steps), 2);   % 200000 x 200 (about 320 MB)
X = W + mu * t;                                      % X_t = W_t + mu t
WT = W(:, end); XT = X(:, end);
clear W
Z = exp(-mu * WT - 0.5 * mu^2 * T);
w = Z / mean(Z);                                     % self-normalised weights

fprintf('%-35s %.6f\n', 'E_P[Z_T]', mean(Z));
fprintf('%-35s %.6f\n', 'E_P[X_T]', mean(XT));
fprintf('%-35s %.6f\n', 'E_Q[X_T]', mean(Z .* XT));
fprintf('%-35s %.6f\n', 'Var_Q[X_T]', mean(Z .* XT.^2) - mean(Z .* XT)^2);
fprintf('%-35s %.6f\n', 'E_Q[X_T^4]/3', mean(Z .* XT.^4) / 3);   % should be T^2 = 1

% quadratic variation along 5 paths (identical under P and Q)
qv = sum(diff([zeros(5, 1), X(1:5, :)], 1, 2).^2, 2);
fprintf('%-35s %s\n', 'quadratic variation (5 paths)', mat2str(qv', 4));

% increment over [0.5, 1] should be N(0, 0.5) and uncorrelated with X_0.5 under Q
half = n_steps / 2;
Xh = X(:, half);
inc = XT - Xh;
fprintf('%-35s %.6f\n', 'E_Q[X_T - X_0.5]', mean(Z .* inc));
fprintf('%-35s %.6f\n', 'Var_Q[X_T - X_0.5]', mean(Z .* inc.^2) - mean(Z .* inc)^2);
fprintf('%-35s %.6f\n', 'Cov_Q(X_0.5, X_T - X_0.5)', ...
    mean(Z .* inc .* Xh) - mean(Z .* inc) * mean(Z .* Xh));

% Figure 1: histogram of X_T under P vs reweighted under Q, and weighted paths
edges = linspace(-4, 5, 91);
width = edges(2) - edges(1);
centers = edges(1:end-1) + width / 2;
bin = discretize(XT, edges);
ok = ~isnan(bin);
hP = accumarray(bin(ok), 1, [90 1]) / (sum(ok) * width);
hQ = accumarray(bin(ok), w(ok), [90 1]) / (sum(w(ok)) * width);
grid = linspace(-4, 5, 400);
npdf = @(x, m, s) exp(-0.5 * ((x - m) / s).^2) / (s * sqrt(2 * pi));

f = figure('Position', [100 100 1000 380], 'Visible', 'off');
subplot(1, 2, 1); hold on;
bar(centers, hP, 1, 'FaceColor', [0.12 0.47 0.71], 'FaceAlpha', 0.55, 'EdgeColor', 'none');
bar(centers, hQ, 1, 'FaceColor', [1.00 0.50 0.05], 'FaceAlpha', 0.55, 'EdgeColor', 'none');
plot(grid, npdf(grid, mu * T, sqrt(T)), 'k--', 'LineWidth', 1);
plot(grid, npdf(grid, 0, sqrt(T)), 'k-', 'LineWidth', 1);
title('Terminal value X_T (\mu = 0.8, T = 1)');
legend('samples of X_T under P', 'same samples, weighted by Z_T', ...
    'N(\mu T, T)', 'N(0, T)', 'Location', 'northwest', 'FontSize', 7);
box on;

subplot(1, 2, 2); hold on;
idx = randperm(n_paths, 40);
zs = sort(Z(idx));
zmax = zs(ceil(0.95 * numel(zs)));
cmap = parula(256);
for i = idx
    c = cmap(1 + round(255 * min(Z(i) / zmax, 1)), :);
    plot(t, X(i, :), 'Color', c, 'LineWidth', 0.8, 'HandleVisibility', 'off');
end
plot(t, mu * t, 'r--', 'LineWidth', 1.5);
yline(0, 'k', 'LineWidth', 1);
title('Paths of X_t coloured by weight Z_T (yellow = heavy)');
xlabel('t');
legend('P-mean \mu t', 'Q-mean 0', 'FontSize', 8);
box on;
exportgraphics(f, fullfile(figdir, 'fig1_drift_removal_matlab.png'), 'Resolution', 160);
close(f);
end


%% ------------------------------------------------------------------------
% Experiment 2: importance sampling of p = P(W_T > a)
% Sample under Q where W has drift a/T, reweight with dP/dQ.
% -------------------------------------------------------------------------
function experiment2(figdir)
a = 4.0; T = 1.0; sizes = [1e3 1e4 1e5 1e6]; reps = 50;
exact = 0.5 * erfc(a / sqrt(T) / sqrt(2));          % standard normal tail
theta = a / T;
rows = zeros(numel(sizes), 5);
for j = 1:numel(sizes)
    n = sizes(j);
    naive = zeros(reps, 1); isamp = zeros(reps, 1);
    for r = 1:reps
        W = sqrt(T) * randn(n, 1);
        naive(r) = mean(W > a);
        % under Q: W_T = theta T + B_T; dP/dQ = exp(-theta W_T + theta^2 T / 2)
        Wq = theta * T + sqrt(T) * randn(n, 1);
        lr = exp(-theta * Wq + 0.5 * theta^2 * T);
        isamp(r) = mean((Wq > a) .* lr);
    end
    rows(j, :) = [n, mean(naive), mean(abs(naive - exact)) / exact, ...
                  mean(isamp), mean(abs(isamp - exact)) / exact];
end

fprintf('exact P(W_1 > 4) = %.4e\n', exact);
fprintf('%8s %12s %13s %12s %10s\n', 'n', 'naive mean', 'naive relerr', 'IS mean', 'IS relerr');
for j = 1:size(rows, 1)
    fprintf('%8d %12.3e %13.3f %12.4e %10.4f\n', rows(j, :));
end

f = figure('Position', [100 100 550 360], 'Visible', 'off');
loglog(rows(:, 1), rows(:, 3), 'o-', rows(:, 1), rows(:, 5), 's-');
xlabel('number of samples'); ylabel('mean relative error');
title('Estimating P(W_1 > 4) \approx 3.17\times10^{-5}');
grid on;
legend('plain Monte Carlo', 'Girsanov importance sampling');
exportgraphics(f, fullfile(figdir, 'fig2_importance_sampling_matlab.png'), 'Resolution', 160);
close(f);
end
