#!/usr/bin/env wolframscript

ClearAll["Global`*"];
failed = 0;
check[name_, lhs_, rhs_, assumptions_: True] := Module[{ok},
  ok = TrueQ[FullSimplify[lhs == rhs, Assumptions -> assumptions]];
  If[ok,
    Print["PASS ", name],
    failed++; Print["FAIL ", name, "  lhs=", lhs, "  rhs=", rhs]
  ];
];

intensity = c1 (e - ep) Sqrt[ep];
rate = Integrate[intensity, {ep, 0, e}, Assumptions -> e > 0 && c1 > 0];
check["scalar integrated rate", rate, (4/15) c1 e^(5/2), e > 0 && c1 > 0];
pdf = FullSimplify[e (intensity /. ep -> e u)/rate,
  Assumptions -> e > 0 && c1 > 0 && 0 < u < 1];
check["scalar retained fraction density", pdf, (15/4) Sqrt[u] (1-u),
  0 < u < 1];
mom = Integrate[u^k pdf, {u, 0, 1}, Assumptions -> k >= 0];
check["scalar power moment", mom, 15/((2 k + 3) (2 k + 5)), k >= 0];
check["scalar self-similar rate-fraction moment", mom /. k -> 5 s/2,
  (3/5)/((s+3/5) (s+1)), s >= 0];
check["scalar instantaneous drift in scaled units",
  e^(5/2) e ((mom /. k -> 1) - 1), -(4/7) e^(7/2), e > 0];

meanField = (1 + (10/7) t)^(-2/5);
check["deterministic scalar drift closure", D[meanField,t],
  -(4/7) meanField^(7/2), t >= 0];

integratedMark = Integrate[u^(1/2) (1-u)^(n+1),{u,0,1},
  Assumptions -> Element[n, Integers] && n >= 0];
check["marked beta normalization", FunctionExpand[integratedMark/Beta[3/2,n+2]],
  1, Element[n,Integers] && n >= 0];
check["marked mean retained fraction", FunctionExpand[Beta[5/2,n+2]/Beta[3/2,n+2]],
  3/(2 n+7), Element[n,Integers] && n >= 0];
check["channel mass below K", Sum[(1-q) q^n,{n,0,k-1}], 1-q^k,
  0 < q < 1 && Element[k,Integers] && k >= 1];

killed = {{-alpha-r0, alpha},{beta,-beta-r1}};
survivalDerivative[d_] := {1,0} . MatrixPower[killed,d] . {1,1};
check["first waiting time survival slope", survivalDerivative[1], -r0];
check["nonexponential silent interval test",
  survivalDerivative[2]-survivalDerivative[1]^2, alpha (r0-r1)];

coords = {t, r, theta, phi};
assumeRN = r>0 && charge>0 && 0<theta<Pi && Element[mass, Reals] &&
  r^2-2 mass r+charge^2 != 0;
f = 1-2 mass/r+charge^2/r^2;
metric = DiagonalMatrix[{-f, 1/f, r^2, r^2 Sin[theta]^2}];
inv = Simplify[Inverse[metric]];
conn = Table[Simplify[Sum[
  inv[[a,d]] (D[metric[[d,c]], coords[[b]]] + D[metric[[d,b]], coords[[c]]]
    - D[metric[[b,c]], coords[[d]]])/2, {d,1,4}]], {a,1,4},{b,1,4},{c,1,4}];
ricci = Table[FullSimplify[Sum[
  D[conn[[k,i,j]],coords[[k]]] - D[conn[[k,i,k]],coords[[j]]] +
  Sum[conn[[k,i,j]] conn[[l,k,l]]-conn[[l,i,k]] conn[[k,j,l]],{l,1,4}],
  {k,1,4}],Assumptions->assumeRN],{i,1,4},{j,1,4}];
scalar = Simplify[Tr[inv . ricci],Assumptions->assumeRN];
check["RN Ricci scalar",scalar,0,assumeRN];
check["RN mixed Einstein tensor",inv . ricci - IdentityMatrix[4] scalar/2,
  (charge^2/r^4) DiagonalMatrix[{-1,-1,1,1}],assumeRN];

hp = 1+x^2/2+x Sqrt[1+x^2/4];
surface = x Sqrt[1+x^2/4]/hp^2;
check["RN fixed-charge outer-horizon series",Normal[Series[hp,{x,0,3}]],
  1+x+x^2/2+x^3/8];
check["RN fixed-charge surface-gravity series",Normal[Series[surface,{x,0,3}]],
  x-2 x^2+17 x^3/8];
If[failed>0, Exit[1], Exit[0]];
