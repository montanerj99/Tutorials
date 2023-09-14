import numpy as np
import math
import scipy.stats
import matplotlib.pyplot as plt

def WaveFunction1_test1(wavefunction):
    coords=np.array([[1.0,0.5,0.3],[-0.2,0.1,-0.1]])
    ions=np.array([[-0.7,0.0,0.0],[0.7,0.0,0.0]])
    if np.abs(wavefunction(coords,ions)-0.496585)<1e-5:
        return True
    else:
        return False


def psi(coords,ions):
    #variational parameter
    a = 0.5

    return math.exp(-a*(np.dot(coords[0],coords[0])+np.dot(coords[1],coords[1])))



def VMC(wf,numSteps):
  R=np.zeros((2,3),float)
  movesAttempted=0.0
  movesAccepted=0.0
  #displacement parameter
  s=.05

  for step in range(numSteps):
     for ptcl in range(len(R)):
        
        #randomly displace particle
        sign = np.random.randint(2)
        dir = np.random.randint(3)
        R[ptcl][dir] = R[ptcl][dir] + ((-1)**sign)*s

        p = wf.psi(R)
        r = np.random.random()

        #revert if rejecting
        if(p < r):
            R[ptcl][dir] = R[ptcl][dir] + ((-1)**sign)*s
        else:
            movesAccepted += 1
        
        movesAttempted += 1

      # here you will compute other things in the next steps
  print ("Acceptance ratio: ", movesAccepted/movesAttempted)
  return

def LaplacianPsiOverPsi(wavefunction, coords, ions):
    #returns kinetic term of local energy
    lp = 0.0
    s = .05
    ps = wavefunction(coords,ions)
    for i in range(3):

        for j in range(len(coords)):
            coords[j][i] += s
        psp = wavefunction(coords,ions)
  
        for j in range(len(coords)):
            coords[j][i] -= 2*s
        psm = wavefunction(coords,ions)

        for j in range(len(coords)):
            coords[j][i] += s

        lp += (psp+psm-2*ps)/(s**2)

    return (-1*lp/(2*ps))


def LocalEnergy(wavefunction, coords, ions):
    #returns potential term of local energy
    V = 0.0
    for i in range(len(coords)):
        for j in range(len(ions)):
            rie = coords[i] - ions[j]
            V += -1/(math.sqrt(np.dot(rie,rie)))
    
    for i in range(len(coords)-1):
        for j in range(i+1,len(coords)):
            ree = coords[i] - coords[j]
            V += 1/(math.sqrt(np.dot(ree,ree)))

    for i in range(len(ions)-1):
        for j in range(i+1,len(ions)):
            rii = ions[i] - ions[j]
            V += 1/(math.sqrt(np.dot(rii,rii)))
    
    return V + LaplacianPsiOverPsi(wavefunction, coords, ions)



class Histogram:
    def Init(self,startPoint, endPoint,numPoints):
       #here we will write code to set up our class.
       self.hist= np.zeros(numPoints,float)
       self.start = startPoint
       self.end = endPoint
       return
    def Add(self,data):  
      #add some code here 
        if((data > self.end) or (data < self.start)):
            return
        ind = math.floor((data-self.start)*len(self.hist)/(self.end-self.start))
        self.hist[ind] += 1
        return
    def Plot(self):
        # let's just plot the histogram
        axis = np.zeros(len(self.hist),float)
        for i in range(len(axis)):
            axis[i] = self.start+(i+1/2)*(self.end-self.start)/len(self.hist)
        axis = np.reshape(axis,(1,len(axis)))
        self.hist = np.reshape(self.hist,(1,len(self.hist)))
        plt.plot(axis,self.hist,'bo')
        plt.show()
        return

class WaveFunctionClass:

    def psi(self, coords):
        return math.exp(-self.a*(np.dot(coords[0],coords[0])+np.dot(coords[1],coords[1])))
    
    def SetIons(self, ions):
        self.ions = ions
        return

    def SetAlpha(self, a):
        self.a = a
        return
    
    def LaplacianPsiOverPsi(self, coords):
    #returns kinetic term of local energy
        lp = 0.0
        s = .05
        ps = self.psi(coords)
        for i in range(3):

            for j in range(len(coords)):
                coords[j][i] += s
            psp = self.psi(coords)

            for j in range(len(coords)):
                coords[j][i] -= 2*s
            psm = self.psi(coords)

            for j in range(len(coords)):
                coords[j][i] += s

            lp += (psp+psm-2*ps)/(s**2)
        return (-1*lp/(2*ps))
    
    def LocalEnergy(self, coords):
    #returns potential term of local energy
        V = 0.0
        for i in range(len(coords)):
            for j in range(len(self.ions)):
                rie = coords[i] - self.ions[j]
                V += -1/(math.sqrt(np.dot(rie,rie)))
    
        for i in range(len(coords)-1):
            for j in range(i+1,len(coords)):
                ree = coords[i] - coords[j]
                V += 1/(math.sqrt(np.dot(ree,ree)))

        for i in range(len(self.ions)-1):
            for j in range(i+1,len(self.ions)):
                rii = self.ions[i] - self.ions[j]
                V += 1/(math.sqrt(np.dot(rii,rii)))
    
        return V + self.LaplacianPsiOverPsi(coords)
    
    

    



#actual test
if(WaveFunction1_test1(psi)):
    print("Wavefunction Test Passed")
else:
    print("Wavefunction Test Failed")

myHist=Histogram()
myHist.Init(-10,10,100)
sigma=2.0
randNums=np.random.randn(10000)*sigma
for r in randNums:
    myHist.Add(r)
myHist.Plot()

R=np.zeros((2,3),float)
R[0]=[1.0,0.3,0.2]
R[1]=[2.0,-0.2,0.1]
ions=np.array([[-0.7,0.0,0.0],[0.7,0.0,0.0]])
print(LocalEnergy(psi,R,ions))

wf=WaveFunctionClass()
wf.SetIons(np.array([[0.7,0.0,0.0],[-0.7,0.0,0.0]]))
wf.SetAlpha(0.5)
print ("Psi should be 0.496585 when given coords as numpy.array([[1.0,0.5,0.3],[-0.2,0.1,-0.1]) and is ",wf.psi(np.array([[1.0,0.5,0.3],[-0.2,0.1,-0.1]])))
R=np.zeros((2,3),float)
R[0]=[1.0,0.3,0.2]
R[1]=[2.0,-0.2,0.1]
print ( "The local energy should be -1.819 and is ",wf.LocalEnergy(R))
print ("The acceptance ratio of this VMC run should be about 0.323 and plot the density as above")
eList=VMC(wf,10000)
#myStats=scipy.stats.Stats(np.array(eList))
#print ("Your statistics should be approximately  (-0.885, 1.325, 0.028, 5.613)",myStats)