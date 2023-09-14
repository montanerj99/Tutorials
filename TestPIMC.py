from PIMC import *
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D # enable 3D

numParticles=2
numTimeSlices=5
tau=0.5
lam=0.5
Path=PathClass(ReadArray("data/TestPath.dat"),tau,lam)
Path.SetPotential(ZeroFunction)
Path.SetCouplingConstant(0.0)
print( "My slice 0 of the particle 1 (really the second particle) in the z dimension is %14.12f. "%Path.beads[0,1,2] )

print( "The value of the kinetic action is ", Path.KineticAction(1,2) )

Path.SetPotential(HarmonicOscillator)
print( "The value of the external potential is", Path.Vext(np.array([0.1,0.3,0.1])))

print( "The value of the potential action between slice 1 and 2 (with a harmonic external potential is)", Path.PotentialAction(1,2))

tau=0.1
lam=0.5
numTimeSlices=5
numParticles=2
Path=PathClass(np.zeros((numTimeSlices,numParticles,3),float),tau,lam)
Path.SetPotential(ZeroFunction)
NumSteps=2000
#print( PIMC(NumSteps,Path,[SingleSliceMove]))

tau=0.5
lam=0.5
numTimeSlices=20
numParticles=2
Path=PathClass(np.zeros((numTimeSlices,numParticles,3),float),tau,lam)
Path.SetPotential(HarmonicOscillator)
Path.SetCouplingConstant(3.0)
numSteps=5000
#print( PIMC(numSteps,Path,[BisectionMove,DisplaceMove]))

Path.SetPotential(DoubleWell)
Path.SetCouplingConstant(0.0)
print (PIMC(numSteps,Path,[BisectionMove,DisplaceMove],"DoubleWellNoCoupling"))

fig = plt.figure()
ax  = fig.add_subplot(1,1,1,projection='3d')
ax.set_xlabel('x',fontsize=16)
ax.set_ylabel('y',fontsize=16)
ax.set_zlabel('z',fontsize=16)
Path.draw_beads_3d(ax,Path.beads)
fig.tight_layout()
#fig.savefig('figures/test_beads.png',dpi=300)
plt.title("Double Well without Coupling")
plt.show()

XDensity1 = Histogram()
XDensity1.Init(-5,5,50)
CalcDensity(Path,XDensity1)
XDensity1.Plot()

Path.SetCouplingConstant(1.0)
print (PIMC(numSteps,Path,[BisectionMove,DisplaceMove],"DoubleWellRepulsive"))

fig = plt.figure()
ax  = fig.add_subplot(1,1,1,projection='3d')
ax.set_xlabel('x',fontsize=16)
ax.set_ylabel('y',fontsize=16)
ax.set_zlabel('z',fontsize=16)
Path.draw_beads_3d(ax,Path.beads)
fig.tight_layout()
#fig.savefig('figures/test_beads.png',dpi=300)
plt.title("Double Well with Coupling")
plt.show()

XDensity2 = Histogram()
XDensity2.Init(-5,5,50)
CalcDensity(Path,XDensity2)
XDensity2.Plot()




