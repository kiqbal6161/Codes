%% Assignment 4: LMI feasibility example (Lecture 5), MATLAB / LMI Lab
% Needs the Robust Control Toolbox (setlmis, lmivar, lmiterm, feasp).
clear; clc; close all;

%% Data of the problem
RR = 1;
A   = [-RR -1; 1 0];
B_2 = [1; 0];
C   = [RR 1];
nn = size(A,1); m2 = size(B_2,2); pp = size(C,1);
G = null(B_2');                 % G'*B_2 = 0
setlmis([]);

%% Decision variables
W1 = lmivar(1,[nn-m2 1]);       % symmetric (nn-m2)x(nn-m2)
W2 = lmivar(1,[pp 1]);          % symmetric pp x pp
Y  = lmivar(2,[nn pp]);         % full nn x pp

%% LMI 1:  0 < G*W1*G' + C'*W2*C   (i.e. P > 0)
lmiterm([-1 1 1 W1],G,G');
lmiterm([-1 1 1 W2],C',C);
%% LMI 2:  P*A + A'*P - Y*C - C'*Y' < 0
lmiterm([2 1 1 W1],G,G'*A,'s');
lmiterm([2 1 1 W2],C',C*A,'s');
lmiterm([2 1 1 Y],-1,C,'s');

%% Solve
lmis = getlmis;
[tmin, xfeas] = feasp(lmis);
fprintf('tmin = %.4f  (feasible if negative)\n', tmin);

%% Recover the matrices
W1 = dec2mat(lmis,xfeas,W1);
W2 = dec2mat(lmis,xfeas,W2);
Y  = dec2mat(lmis,xfeas,Y);
P = G*W1*G' + C'*W2*C
L = P\Y                         % same as inv(P)*Y
F = B_2'*C'*W2

%% Checks
disp('eig(P) (should be > 0):');               disp(eig(P)');
disp('eig(PA+A''P-YC-C''Y'') (should be < 0):'); disp(eig(P*A+A'*P-Y*C-C'*Y')');
disp('P*B_2 - C''*F'' (should be 0):');         disp((P*B_2 - C'*F')');
disp('eig(A-L*C) (should have Re < 0):');       disp(eig(A-L*C).');

%% Simulate the observer with an unknown input xi(t) through B_2
dt = 1e-4; tt = 0:dt:10; rho = 1.5;
x = [1;-1]; xh = [0;0]; E = zeros(2,numel(tt));
for k = 1:numel(tt)
    xi = 0.8*sin(2*tt(k)) + 0.4*sign(sin(0.7*tt(k)));
    ey = C*xh - C*x;
    nu = -rho*sign(F*ey);
    x  = x  + dt*(A*x + B_2*xi);
    xh = xh + dt*(A*xh - L*ey + B_2*nu);
    E(:,k) = xh - x;
end
figure; plot(tt,E); grid on; legend('e_1','e_2');
xlabel('t'); ylabel('estimation error'); title('Observer error with unknown input');
