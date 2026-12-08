%% Assignment 3: supply-chain MPC (lecture slides p19-23), MATLAB version
% Same model as supply_chain_mpc.py. Needs the Optimization Toolbox (quadprog).
clear; clc; close all;

n = 5; m = 9; xmax = 1; umax = 0.05; T = 5; steps = 50;
x0 = [1;0;0;1;1];
tail = [1 1 1 3 3 4 2 5 4];
head = [5 3 2 5 2 3 4 0 0];            % 0 = sale (leaves the network)
Ain = zeros(n,m); Aout = zeros(n,m);
for j = 1:m
    Aout(tail(j),j) = 1;
    if head(j) > 0, Ain(head(j),j) = 1; end
end
B = Ain - Aout;
s = [ones(7,1); -ones(2,1)];           % shipping cost, minus sales revenue

% --- closed-loop MPC ---
x = zeros(n,steps+1); u = zeros(m,steps); x(:,1) = x0; J = 0;
for t = 1:steps
    U = solve_plan(x(:,t), T, B, Aout, s, xmax, umax, true);
    u(:,t) = max(U(:,1),0);
    J = J + sum(x(:,t) + x(:,t).^2) + s'*u(:,t);
    x(:,t+1) = x(:,t) + B*u(:,t);
end
fprintf('MPC cost (T=5): %.2f   (slide: 69.5)\n', J);

% --- "optimal" cost: one long 50-step problem, no terminal cost ---
[~, Vopt] = solve_plan(x0, 50, B, Aout, s, xmax, umax, false);
fprintf('Optimal cost:   %.2f   (slide: 68.2)\n', Vopt);

figure;
subplot(2,1,1); stairs(0:steps, x([1 3],:)'); legend('x_1','x_3'); ylabel('inventory');
subplot(2,1,2); stairs(0:steps-1, u([3 4],:)'); legend('u_3','u_4'); ylabel('flow'); xlabel('t');

function [U, V] = solve_plan(xinit, T, B, Aout, s, xmax, umax, terminal)
% decision vector z = [x(1);...;x(T); u(0);...;u(T-1)]
[n,m] = size(B); nx = n*T; nz = nx + m*T;
H = zeros(nz); f = zeros(nz,1);
for k = 1:T-1                           % storage cost on x(1)..x(T-1)
    idx = (k-1)*n+(1:n);
    H(idx,idx) = 2*eye(n); f(idx) = 1;
end
idxT = (T-1)*n+(1:n);                   % last state x(T)
if terminal
    f(idxT) = 10;                       % terminal cost 10*1'x(T)
else
    H(idxT,idxT) = 2*eye(n); f(idxT) = 1;
end
f(nx+1:end) = repmat(s, T, 1);
% dynamics x(k+1) = x(k) + B u(k)
Aeq = zeros(nx,nz); beq = zeros(nx,1);
% shipping limit Aout u(k) <= x(k)
Ain_ = zeros(nx,nz); bin = zeros(nx,1);
for k = 1:T
    r = (k-1)*n+(1:n); cu = nx+(k-1)*m+(1:m);
    Aeq(r,r) = eye(n); Aeq(r,cu) = -B;
    Ain_(r,cu) = Aout;
    if k == 1
        beq(r) = xinit; bin(r) = xinit;
    else
        Aeq(r,r-n) = -eye(n); Ain_(r,r-n) = -eye(n);
    end
end
lb = zeros(nz,1); ub = [xmax*ones(nx,1); umax*ones(m*T,1)];
opts = optimoptions('quadprog','Display','off');
[z, fval] = quadprog(H,f,Ain_,bin,Aeq,beq,lb,ub,[],opts);
U = reshape(z(nx+1:end), m, T);
V = fval + sum(xinit + xinit.^2);       % add the constant cost of x(0)
end
