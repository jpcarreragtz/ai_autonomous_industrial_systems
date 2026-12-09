$offListing
$offSymXRef offSymList
$title Photobioreactor optimal control - the OptiML hackathon problem as an equation-based NLP
* =================================================================================
* WHAT THIS FILE IS
*   An EXTENSION written after the summer school (December 2026). It is not part
*   of what was submitted at Imperial.
*
*   In the hackathon the reactor was a "black box": an optimiser could only try a
*   set of controls, run the simulation, and read one number back (80 tries).
*   Here the same reactor is written as equations that the solver can see. The
*   solver then uses derivatives of those equations and needs no trial and error.
*
* THE PROBLEM (same model, parameters and bounds as student_notebook.ipynb)
*   States      X biomass, S substrate, P product                      [g/L]
*   Controls    Sin(seg) feed concentration, 3 constant pieces, 0 to 15  [g/L]
*               I0(seg)  light intensity,    3 constant pieces, 0 to 800
*   Objective   maximise J = integral of P dt from 0 to 200 h          [g h/L]
*
* HOW THE DIFFERENTIAL EQUATIONS BECOME ALGEBRA
*   Time is cut into N equal steps of length dt. Over one step the implicit
*   midpoint rule says
*        x(end) - x(start) = dt * f( average of x(start) and x(end) )
*   One such equation per state and per step replaces dx/dt = f(x). The rule is
*   second-order accurate (halving dt cuts the error by about four).
*   check_gams_solution.py integrates the true ODE with the controls found here
*   and compares the two values of J, which measures that error directly.
*
* HOW TO RUN
*   gams photobioreactor_optimal_control.gms            (add lo=0 for a quiet run)
*   Full path if gams is not on the PATH (macOS):
*   /Library/Frameworks/GAMS.framework/Versions/Current/Resources/gams <file>.gms
*   Options:  --N=300        number of time steps (must be a multiple of 3)
*             --SOLVER=conopt4   any NLP solver you have (default ipopt)
*   N = 150 gives 760 variables and 751 equations, inside the 1000/1000 limit
*   of the free GAMS demo licence for nonlinear models.
*
* RESULTS
*   Printed to the terminal and saved next to this file as
*   photobioreactor_optimal_control_results.txt  (clean table)
*   photobioreactor_optimal_control_solution.csv (read by the Python check)
* =================================================================================

$if not set N      $set N 150
$if not set SOLVER $set SOLVER ipopt

* ═════════════════════════════ DATA (from the notebook) ═══════════════════════════
Scalars
   mu_max  'maximum specific growth rate, 1/h'            / 0.05   /
   K_S     'substrate half-saturation, g/L'               / 0.01   /
   K_I_S   'substrate inhibition constant, g/L'           / 1.0    /
   K_L     'light half-saturation'                        / 50.0   /
   K_I_L   'photoinhibition constant'                     / 400.0  /
   k_d     'biomass decay rate, 1/h'                      / 0.001  /
   Y_XS    'biomass yield on substrate, g/g'              / 0.5    /
   alpha   'growth-associated product coefficient, g/g'   / 0.2    /
   beta    'non-growth product coefficient, 1/h'          / 0.001  /
   k_deg   'product degradation rate, 1/h'                / 0.0005 /
   k_att   'light attenuation coefficient, L/(g m)'       / 0.5    /
   H       'light path length, m'                         / 0.1    /
   D       'dilution rate, 1/h'                           / 0.01   /
   tf      'final time, h'                                / 200    /
   X0      'initial biomass, g/L'                         / 0.05   /
   S0      'initial substrate, g/L'                       / 0.5    /
   P0      'initial product, g/L'                         / 0.0    /
   Sin_max 'upper bound of the feed concentration, g/L'   / 15     /
   I0_max  'upper bound of the light intensity'           / 800    / ;
* ══════════════════════════════ END OF DATA ═══════════════════════════════════════

Sets
   k      'time nodes; node 0 is t = 0'     / 0*%N% /
   seg    'control pieces'                  / s1*s3 /
   st     'starting points for the solver'  / notebook_guess, low_light, high_feed /
   e(k)   'steps: step k ends at node k'
   inSeg(k,seg) 'step k belongs to control piece seg' ;

Scalars
   N      'number of time steps'  / %N% /
   dt     'step length, h (named dt because GAMS ignores case: h would be the same symbol as H)' ;
dt = tf / N;
abort$(mod(N,3) <> 0) 'N must be a multiple of 3 so that control switches fall on nodes';

e(k) = yes$(ord(k) > 1);
inSeg(k,seg)$e(k) = yes$(ceil((ord(k) - 1) / (N/3)) = ord(seg));

Parameters
   t(k)                'time at node k, h'
   SinStart(st,seg)    'starting feed profile for each start'
   I0Start(st,seg)     'starting light profile for each start' ;
t(k) = (ord(k) - 1) * dt;

* Start 1 is the example guess written in the notebook. The other two are
* deliberately different, to see whether the solver ends in the same place.
Table SinStart(st,seg)
                    s1     s2     s3
   notebook_guess   0.5    0.8    1.1
   low_light        1.0    1.0    1.0
   high_feed        3.0    3.0    3.0 ;
Table I0Start(st,seg)
                    s1     s2     s3
   notebook_guess   150    300    450
   low_light        100    100    100
   high_feed        400    400    400 ;

Positive Variables
   X(k)      'biomass at node k, g/L'
   S(k)      'substrate at node k, g/L'
   P(k)      'product at node k, g/L'
   Iavg(k)   'depth-averaged light during step k'
   mu(k)     'specific growth rate during step k, 1/h'
   Sin(seg)  'feed concentration of each piece, g/L'
   I0(seg)   'light intensity of each piece' ;
Variable
   J         'accumulated product, g h/L (maximised)' ;

Equations
   light(k)     'Beer-Lambert depth-averaged light'
   growth(k)    'Haldane substrate term times light term with photoinhibition'
   balX(k)      'biomass balance over step k'
   balS(k)      'substrate balance over step k'
   balP(k)      'product balance over step k'
   objective    'J = integral of P dt' ;

* Midpoint values of a step are written (x(k-1) + x(k))/2 directly in the equations.
* Beer-Lambert:  Iavg = I0 (1 - exp(-k_att X H)) / (k_att X H), multiplied through
* by the denominator so that the solver never divides by a variable.
light(e(k))..
   Iavg(k) * k_att * H * (X(k-1) + X(k))/2
      =e= sum(inSeg(k,seg), I0(seg)) * (1 - exp(-k_att * H * (X(k-1) + X(k))/2));

growth(e(k))..
   mu(k) =e= mu_max
           * ((S(k-1) + S(k))/2)
           / (K_S + (S(k-1) + S(k))/2 + sqr((S(k-1) + S(k))/2)/K_I_S)
           * Iavg(k) / (K_L + Iavg(k)) * exp(-Iavg(k)/K_I_L);

balX(e(k))..
   X(k) - X(k-1) =e= dt * (mu(k) - k_d - D) * (X(k-1) + X(k))/2;

balS(e(k))..
   S(k) - S(k-1) =e= dt * ( D * (sum(inSeg(k,seg), Sin(seg)) - (S(k-1) + S(k))/2)
                           - mu(k) * (X(k-1) + X(k))/2 / Y_XS );

balP(e(k))..
   P(k) - P(k-1) =e= dt * ( (alpha*mu(k) + beta) * (X(k-1) + X(k))/2
                           - (D + k_deg) * (P(k-1) + P(k))/2 );

objective..
   J =e= sum(e(k), dt * (P(k-1) + P(k))/2);

Model reactor / all / ;

* Bounds. X is kept away from zero because the light equation needs X > 0.
X.lo(k)   = 1e-6;
X.fx('0') = X0;   S.fx('0') = S0;   P.fx('0') = P0;
Sin.up(seg) = Sin_max;
I0.up(seg)  = I0_max;
Iavg.up(k)  = I0_max;
mu.up(k)    = mu_max;

$onEcho > ipopt.opt
print_level 0
sb yes
print_eval_error no
max_iter 3000
$offEcho

option nlp = %SOLVER%, limrow = 0, limcol = 0, solprint = silent;
reactor.optfile = 1;

Parameters
   Jst(st)          'objective reached from each start'
   ok(st)           '1 if the solver reported a (locally) optimal point'
   mstat(st)        'GAMS model status of each start'
   SinSt(st,seg)    'feed profile found from each start'
   I0St(st,seg)     'light profile found from each start'
   Jbest            'best objective over the starts'  / -inf /
   SinBest(seg), I0Best(seg), Xbest(k), Sbest(k), Pbest(k), muBest(k), IavgBest(k)
   residual         'largest equation violation at the best point' ;

* A local NLP solver only guarantees a LOCAL optimum, so three starts are tried.
* For each start the states are first filled in with a simple explicit Euler
* simulation, which gives the solver a physically sensible first guess.
loop(st,
   Sin.l(seg) = SinStart(st,seg);
   I0.l(seg)  = I0Start(st,seg);
   X.l('0') = X0;  S.l('0') = S0;  P.l('0') = P0;
   loop(e(k),
      Iavg.l(k) = sum(inSeg(k,seg), I0.l(seg))
                  * (1 - exp(-k_att*H*X.l(k-1))) / (k_att*H*X.l(k-1));
      mu.l(k)   = mu_max * S.l(k-1) / (K_S + S.l(k-1) + sqr(S.l(k-1))/K_I_S)
                  * Iavg.l(k) / (K_L + Iavg.l(k)) * exp(-Iavg.l(k)/K_I_L);
      X.l(k) = max(1e-6, X.l(k-1) + dt*(mu.l(k) - k_d - D)*X.l(k-1));
      S.l(k) = max(0, S.l(k-1) + dt*(D*(sum(inSeg(k,seg), Sin.l(seg)) - S.l(k-1))
                                     - mu.l(k)*X.l(k-1)/Y_XS));
      P.l(k) = max(0, P.l(k-1) + dt*((alpha*mu.l(k) + beta)*X.l(k-1)
                                     - (D + k_deg)*P.l(k-1)));
   );
   solve reactor using nlp maximizing J;
   mstat(st)     = reactor.modelstat;
   ok(st)        = (reactor.modelstat <= 2 and reactor.solvestat = 1);
   Jst(st)       = J.l;
*  max(0, .) only removes values such as -1e-9 that an interior-point solver
*  can leave on a variable whose lower bound is zero.
   SinSt(st,seg) = max(0, Sin.l(seg));
   I0St(st,seg)  = max(0, I0.l(seg));
   if(ok(st) and J.l > Jbest,
      Jbest = J.l;
      SinBest(seg) = max(0, Sin.l(seg));   I0Best(seg) = max(0, I0.l(seg));
      Xbest(k) = X.l(k);  Sbest(k) = S.l(k);  Pbest(k) = P.l(k);
      muBest(k) = mu.l(k);  IavgBest(k) = Iavg.l(k);
*     Left side minus right side of all five equation families, evaluated by
*     hand from the solution values: zero means the equations really hold.
      residual = max(
         smax(e(k), abs( IavgBest(k)
                         - sum(inSeg(k,seg), I0.l(seg))
                           * (1 - exp(-k_att*H*(X.l(k-1) + X.l(k))/2))
                           / (k_att*H*(X.l(k-1) + X.l(k))/2) )),
         smax(e(k), abs( mu.l(k) - mu_max
                         * ((S.l(k-1) + S.l(k))/2)
                         / (K_S + (S.l(k-1) + S.l(k))/2 + sqr((S.l(k-1) + S.l(k))/2)/K_I_S)
                         * Iavg.l(k) / (K_L + Iavg.l(k)) * exp(-Iavg.l(k)/K_I_L) )),
         smax(e(k), abs( X.l(k) - X.l(k-1)
                         - dt*(mu.l(k) - k_d - D)*(X.l(k-1) + X.l(k))/2 )),
         smax(e(k), abs( S.l(k) - S.l(k-1)
                         - dt*( D*(sum(inSeg(k,seg), Sin.l(seg)) - (S.l(k-1) + S.l(k))/2)
                               - mu.l(k)*(X.l(k-1) + X.l(k))/2/Y_XS ) )),
         smax(e(k), abs( P.l(k) - P.l(k-1)
                         - dt*( (alpha*mu.l(k) + beta)*(X.l(k-1) + X.l(k))/2
                               - (D + k_deg)*(P.l(k-1) + P.l(k))/2 ) )) );
   );
);

option Jst:5, SinSt:4, I0St:3;
display Jst, mstat, SinSt, I0St, Jbest, SinBest, I0Best;

* ------------------------------ CLEAN REPORT -------------------------------------
$ifThen "%system.incParent%" == ""
file frep / '%system.fp%%system.fn%_results.txt' /;
frep.pw = 200;  frep.nz = 0;
put frep;
put '========================================================================' /
    'Photobioreactor optimal control  [GAMS, %SOLVER%, N = %N% steps of ' dt:0:4 ' h]' /
    '========================================================================' /
    '  start             J (g h/L)    Sin s1    Sin s2    Sin s3     I0 s1     I0 s2     I0 s3   solved' /;
loop(st,
   put '  ' st.tl:<16 Jst(st):11:5;
   loop(seg, put SinSt(st,seg):10:4);
   loop(seg, put I0St(st,seg):10:2);
   if(ok(st), put '   yes' /; else put '   NO (model status ' mstat(st):0:0 ')' /;);
);
put / 'Best point' /
      '  J = ' Jbest:0:5 ' g h/L   (hackathon convention: objective = -J = ' (-Jbest):0:5 ')' /
      '  piece      time window (h)        Sin (g/L)       I0' /;
loop(seg,
   put '  ' seg.tl:<8 ((ord(seg)-1)*tf/3):8:2 ' to ' (ord(seg)*tf/3):7:2 SinBest(seg):15:4 I0Best(seg):13:2 /;
);
put / '  End of batch: X = ' Xbest('%N%'):0:4 ' g/L, S = ' Sbest('%N%'):0:4
      ' g/L, P = ' Pbest('%N%'):0:4 ' g/L' /
      '  Largest equation residual at this point = ' residual:12:10 /
      '  Starts solved: ' sum(st, ok(st)):0:0 ' of ' card(st):0:0 /;
putclose frep;

* Solution for check_gams_solution.py: one line of controls, then the trajectory.
file fcsv / '%system.fp%%system.fn%_solution.csv' /;
fcsv.pw = 400;  fcsv.nd = 10;  fcsv.nz = 0;  fcsv.pc = 5;
put fcsv;
put 'record', 'k', 't_h', 'X', 'S', 'P', 'mu', 'Iavg', 'Sin', 'I0', 'J' /;
loop(seg, put 'control', ord(seg):0:0, ((ord(seg)-1)*tf/3):0:6, '', '', '', '', '',
              SinBest(seg):0:10, I0Best(seg):0:10, Jbest:0:10 /);
loop(k, put 'node', (ord(k)-1):0:0, t(k):0:6, Xbest(k):0:10, Sbest(k):0:10, Pbest(k):0:10,
            muBest(k):0:10, IavgBest(k):0:10, '', '', '' /);
putclose fcsv;
execute 'cat "%system.fp%%system.fn%_results.txt"';
$endIf
