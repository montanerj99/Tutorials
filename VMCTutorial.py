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
  energies = []

  for step in range(numSteps):
     for ptcl in range(len(R)):
        
        #randomly displace particle
        disp = [.2*np.random.normal(),.2*np.random.normal(),.2*np.random.normal()]
        orig = R.copy()
        R[ptcl] += disp
        
        p = ((wf.psi(R))**2)/((wf.psi(orig))**2)
        r = np.random.random()

        #revert if rejecting
        if(p < r):
            R[ptcl] -= disp
        else:
            movesAccepted += 1
            energies.append(wf.LocalEnergy(R))
        
        movesAttempted += 1

      # here you will compute other things in the next steps
  #print ("Acceptance ratio: ", movesAccepted/movesAttempted)
  return energies

def linOptimize(wf):

    opt_list = []
    numSteps = 1000

    for i in range(10):
        wf.SetAlpha(.1+.1*i)
        e = VMC(wf,numSteps)
        opt_list.append([.1+.1*i,np.mean(e),np.std(e)/math.sqrt(numSteps)])

    opt = 0
    for i in range(len(opt_list)):
        if(opt_list[i][1]<opt_list[opt][1]):
            opt = i
    #returns index of optimum alpha in list
    return (np.array(opt_list), opt)

def BondLength(wf):

    bondList = []
    ions = np.zeros((2,3),float)

    ions[0][0] = .1
    ions[1][0] = -.1

    #check bond lengths from .2 to 2, incrementing by .2
    for i in range(1,10):
        wf.SetIons(ions)
        (e, opta) = linOptimize(wf)
        bondList.append([.2*i, np.mean(e[:,1]), np.std(e[:,1])/math.sqrt(len(e[:,1]))])

        ions[0][0] += .1
        ions[1][0] -= .1

    opt = 0
    for i in range(len(bondList)):
        if(bondList[i][1] < bondList[opt][1]):
            opt = i
    #returns index of optimum bond length
    return(opt, np.array(bondList))


#optimizes Wavefunction2 object with parameters alpha and beta
def LinOptJastrow(wf):
    #index of best alpha/beta
    bestAlpha = 0
    bestBeta = 0
    N=10
    alphaMat = np.zeros((N,N),float)
    betaMat = np.zeros((N,N),float)
    EMat = np.zeros((N,N),float)

    inc = .99/N

    for i in range(N):
        alphaMat[i].fill(.01 + inc*i)
        betaMat[:,i].fill(.01 + inc*i)
    
    for i in range(N):
        for j in range(N):
            wf.SetParams(alphaMat[i][j], betaMat[i][j])
            EMat[i][j] = np.mean(VMC(wf,1000))
            if(EMat[i][j] < EMat[bestAlpha][bestBeta]):
                bestAlpha = i
                bestBeta = j


    return(alphaMat,betaMat,EMat,(bestAlpha,bestBeta))


def BondLengthJastrow(wf):

    bondList = []
    ions = np.zeros((2,3),float)

    ions[0][0] = .1
    ions[1][0] = -.1

    #check bond lengths from .2 to 2, incrementing by .2
    for i in range(1,10):
        wf.SetIons(ions)
        (aMat, bMat, e, (opta,optb)) = LinOptJastrow(wf)
        bondList.append([.2*i, np.mean(e[:,1]), np.std(e[:,1])/math.sqrt(len(e[:,1]))])

        ions[0][0] += .1
        ions[1][0] -= .1

    opt = 0
    for i in range(len(bondList)):
        if(bondList[i][1] < bondList[opt][1]):
            opt = i
    #returns index of optimum bond length
    return(opt, np.array(bondList))



      

def min(a,b):
    if(a > b):
        return b
    else:
        return a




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
    
class WaveFunction2:

    def SetIons(self, R):
        self.ions = R
        return

    def SetParams(self, a, b):
        self.alpha = a
        self.beta = b
        return

    def psi(self, coords):
        wf = WaveFunctionClass()
        wf.SetAlpha(self.alpha)
        wf.SetIons(self.ions)
        prod = wf.psi(coords)

        r12 = math.sqrt(np.dot(coords[0]-coords[1],coords[0]-coords[1]))
        prod = prod*math.exp(r12/(2+math.sqrt(2/self.beta)*r12))

        for i in range(len(coords)):
            for j in range(len(self.ions)):
                rij = math.sqrt(np.dot(coords[i]-self.ions[j],coords[i]-self.ions[j]))
                prod = prod*math.exp(-rij/(1+(1/math.sqrt(self.beta)*rij)))

        return prod
    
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

    
    
    

#Comparing kinetic/potential energy with/without the Jastrow factor

# wf2 = WaveFunction2()
# wf2.SetParams(.3,.3)
# wf2.SetIons(np.array([[0.7,0.0,0.0],[-0.7,0.0,0.0]]))
# wf=WaveFunctionClass()
# wf.SetIons(np.array([[0.7,0.0,0.0],[-0.7,0.0,0.0]]))
# wf.SetAlpha(0.5)
# x = []
# y = []
# for a in np.arange(-2.0,2.0,.01):
#     x.append(a)
#     y.append([wf.LaplacianPsiOverPsi(np.array([[.4,0,0],[a,0,0]])),wf2.LaplacianPsiOverPsi(np.array([[.4,0,0],[a,0,0]]))])
# y = np.array(y)
# plt.plot(x,y[:,0])
# plt.title('Kinetic Energy without Jastrow')
# plt.ylim(-10,10)
# plt.show()
# plt.plot(x,y[:,1])
# plt.title("Kinetic Energy with Jastrow")
# plt.show()

# x = []
# y = []
# for a in np.arange(-2.0,2.0,.01):
#     x.append(a)
#     y.append([wf.LocalEnergy(np.array([[.4,0,0],[a,0,0]])) - wf.LaplacianPsiOverPsi(np.array([[.4,0,0],[a,0,0]])), wf2.LocalEnergy(np.array([[.4,0,0],[a,0,0]])) - wf2.LaplacianPsiOverPsi(np.array([[.4,0,0],[a,0,0]]))])
# y = np.array(y)
# plt.plot(x,y[:,0])
# plt.title('Potential Energy without Jastrow')
# plt.ylim(-10,10)
# plt.show()
# plt.plot(x,y[:,1])
# plt.title("Potential Energy with Jastrow")
# plt.ylim(-10,10)
# plt.show()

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
#myHist.Plot()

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

(optData, bestAlpha) = linOptimize(wf)
print("Optimized alpha is:", optData[bestAlpha][0])
print("Energy data:",optData)
plt.errorbar(optData[:,0], optData[:,1], optData[:,2],fmt='.')
plt.xlabel("Alpha")
plt.ylabel("Energy")
plt.title("Average Energy vs Alpha")
plt.show()


fit = np.polyfit(optData[:,0], optData[:,1], 2)
print("The minima is at:",-fit[1]/(2*fit[0]))
xi = np.arange(0.0,1.0,.01)
plt.plot(xi,fit[0]*xi*xi+fit[1]*xi+fit[2])
plt.title("Quadratic fit")
plt.xlabel("Alpha")
plt.ylabel("Energy")
plt.show()

# print("Optimizing Bond Length")
# (optBond, bondList) = BondLength(wf)
# print("Optimum bong length:",bondList[optBond][0])
# plt.errorbar(bondList[:,0],bondList[:,1],bondList[:,2],fmt='.')
# plt.title("Optimized Bond Length")
# plt.xlabel("Bond Length")
# plt.ylabel("Energy")
# plt.show()

wf2 = WaveFunction2()
wf2.SetParams(.5,.5)
wf2.SetIons(np.array([[0.7,0.0,0.0],[-0.7,0.0,0.0]]))
(alphaMat,betaMat,EMat,(bestAlpha,bestBeta)) = LinOptJastrow(wf2)
print("Best Alpha:",alphaMat[bestAlpha][bestAlpha])
print("Best Beta:",betaMat[bestBeta][bestBeta])
plt.clf()
plt.pcolor(alphaMat,betaMat,EMat)
plt.colorbar()
plt.title("Optimizing Jastrow")
plt.show()