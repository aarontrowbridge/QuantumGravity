"""Numerical verification of the identities printed in the paper."""
import mpmath as mp
mp.mp.dps=25; pi=mp.pi
Q=lambda l,z:mp.legenq(l,0,z,type=3).real
z=mp.mpf('1.7'); u=mp.mpf('.3')
s=sum(mp.mpf(2*l+1)/(l*(l+1))*(z*z-1)*(l*(z*Q(l,z)-Q(l-1,z))/(z*z-1))*mp.legendre(l,u) for l in range(1,60)); c0=mp.quad(lambda x:mp.log(z-x),[-1,1])/2
print("1 multipoles of ln(z-u):",mp.nstr(mp.log(z-u)-c0-s,3))
eta=mp.mpf('1.3'); print("2 Rindler integral:",mp.nstr(-mp.quad(lambda x:1/(mp.cosh(x)+1)-mp.cosh(eta)/(mp.cosh(x)+mp.cosh(eta)),[-mp.inf,0,mp.inf])-2*(eta*mp.coth(eta)-1),3))
a=mp.mpf('.7');S=mp.mpf('.9');C=mp.mpf('1.3');mu=mp.mpf('.8'); f=lambda ph:mp.exp(a*ph)*mp.besselk(2j*S,mp.sqrt(8*C*mu)*mp.exp(ph/2)); print("3 overlap:",mp.nstr(mp.quad(f,[-60,-20,-5,0,3,6]).real/(.5*(2*C*mu)**(-a)*abs(mp.gamma(a+1j*S))**2)-1,3))
t=mp.mpf('1e5'); G=lambda t:mp.quad(lambda x:x*mp.sinh(2*pi*x)*abs(mp.gamma(a+1j*x))**4*mp.exp(-x*x*t/(2*C)),mp.linspace(0,.08,20))/(pi**2*mp.gamma(2*a)*(2*C)**(2*a)); print("4 late amplitude:",mp.nstr(G(t)*t**1.5/(mp.gamma(a)**4*(2*C)**(mp.mpf(3)/2-2*a)/(2*mp.sqrt(pi)*mp.gamma(2*a)))-1,3))
b=mp.mpf('.6');p1,p2=mp.mpf('.4'),mp.mpf('1.1'); P=lambda p:(b/2+mp.sqrt(p))**2
print("5 Dyson: P-b sqrt(P)-(p-b^2/4) =",mp.nstr(P(p1)-b*mp.sqrt(P(p1))-(p1-b*b/4),3)," ladder:",mp.nstr((2*b/pi)*mp.quad(lambda k:k*k/((P(p1)+k*k)*(P(p2)+k*k)),[0,1,5,mp.inf])-b/(mp.sqrt(P(p1))+mp.sqrt(P(p2))),3))
tau=mp.mpf('2.'); Cc=mp.quad(lambda x:x*x/(2*mp.sqrt(pi)*tau**1.5)*mp.exp(-2*b*x-x*x/(4*tau)),[0,2,10,40]); print("6 Laplace (sqrt p+2b)^-2:",mp.nstr(mp.invertlaplace(lambda p:1/(mp.sqrt(p)+2*b)**2,tau,method='talbot')-Cc,3))
p=mp.mpf(9);q=mp.mpf('9.7');ex=q*mp.sinh(2*pi*q)*abs(mp.gamma(a+1j*(p+q))*mp.gamma(a+1j*(p-q)))**2/(pi**2*mp.gamma(2*a)*(2*C)**(2*a)); la=(q/C)*((p+q)/(2*C))**(2*a-1)*mp.exp(pi*(q-p))*abs(mp.gamma(a+1j*(q-p)))**2/(2*pi*mp.gamma(2*a)); print("7 horizon law/exact weight -1:",mp.nstr(la/ex-1,3)," (order 1/p^2 =",mp.nstr(1/(p+q)**2,3),")")
F=mp.mpf('.37'); w=[mp.mpf(4)**k*mp.mpf('.01') for k in range(-14,14)]; print("8 grid sum vs 2a ln: slope",mp.nstr((sum(mp.log(4)*(1-mp.exp(-x*2*F)) for x in w)-sum(mp.log(4)*(1-mp.exp(-x*F)) for x in w))/mp.log(2),6))
