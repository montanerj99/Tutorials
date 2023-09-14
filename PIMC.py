import math
import numpy as np
import matplotlib.pyplot as plt
import pylab
import CalcStatistics


def ZeroFunction():
   return 0.0


def HarmonicOscillator(pos,mass=1.0,omega=1.0):
    sq = pos[0]**2 + pos[1]**2 + pos[2]**2
    V = .5*mass*(omega**2)*sq
    return V
#return the harmonic oscillator
# potential for a single particle at position r1

def DoubleWell(R):
    a = 2
    s = .1
    V = s*((R[0]-a)**2 + R[1]**2 + R[2]**2)*((R[0]+a)**2 + R[1]**2 + R[2]**2)
    return V

def CalcDensity(Path,DensityHistogram):
    for slice in range(0,Path.NumTimeSlices):
        dist=np.sqrt(np.dot(Path.beads[slice,0],Path.beads[slice,0]))
        DensityHistogram.Add(Path.beads[slice,0,0])
        dist=np.sqrt(np.dot(Path.beads[slice,1],Path.beads[slice,1]))
        DensityHistogram.Add(Path.beads[slice,1,0])
    return


def ReadArray(fname):
    io = open(fname, 'r')
    line = io.readline()
    if (line[0] != '#'):
        print('Error in ReadArray!')
        exit()
    splitline = line.split()[1:]
    dim = []
    for i in splitline:
        dim.append (int(i))
    dimtuple = tuple(dim)

    data = np.loadtxt(fname)
    return data.reshape(dimtuple)


def PIMC(numSteps, Path, moveList, name='test'):
    observableSkip=1
    EnergyTrace=[]
    numAccept = np.zeros((len(moveList)),int)
#    PD = PathDump(name+'PathDump.h5')
    for steps in range(0,numSteps):
        for mi in range(0,len(moveList)):
            if (moveList[mi](Path)):
                numAccept[mi] += 1
            if steps % observableSkip==0: #and steps>1000:
                EnergyTrace.append(Path.Energy())
#                PairCorrelationFunction(Path,PairHistogram)
#                CalcDensity(Path,DensityHistogram)
#                PD.dump(Path)
        for mi in range(0,len(moveList)):
            print( 'Accept ratio = %1.3f' % ((numAccept[mi]+0.0)/numSteps))
    print( CalcStatistics.Stats(np.array(EnergyTrace)))
    pylab.plot(EnergyTrace)
    pylab.savefig(name+"Energy.png")
#    PairHistogram.plotMeNorm(name+"PairCorrelation.png")
#    DensityHistogram.plotMe(name+"Density.png")
    pylab.show()


def SingleSliceMove(Path,sigma=0.1):
    Path.RelabelBeads()

    K01 = Path.KineticAction(0,1)
    K12 = Path.KineticAction(1,2)
    V01 = Path.PotentialAction(0,1)
    V12 = Path.PotentialAction(1,2)
    old = K01 + K12 + V01 + V12

    prt = np.random.randint(0,Path.NumParticles)
    disp = np.random.random(3)

    #disp from -1 to 1
    for i in range(3):
        disp[i] = (disp[i] - .5)*2

    #displace particle
    Path.beads[1,prt,0] = Path.beads[1][prt][0] + disp[0]
    Path.beads[1,prt,1] = Path.beads[1][prt][1] + disp[1]
    Path.beads[1,prt,2] = Path.beads[1][prt][2] + disp[2]

    K01 = Path.KineticAction(0,1)
    K12 = Path.KineticAction(1,2)
    V01 = Path.PotentialAction(0,1)
    V12 = Path.PotentialAction(1,2)
    new = K01 + K12 + V01 + V12

    r = np.random.random()
    r = np.log(r)

    p = -(new-old)

    #if not accepting move, revert back
    if(p < r):
        Path.beads[1,prt,0] = Path.beads[1][prt][0] - disp[0]
        Path.beads[1,prt,1] = Path.beads[1][prt][1] - disp[1]
        Path.beads[1,prt,2] = Path.beads[1][prt][2] - disp[2]
        return False
    else:
        return True
    #return true if accepted, otherwise return false

def DisplaceMove(Path):
    # First, compute the total potential action for all time slices.
    # This move won't change the kinetic action, so you don't need to compute it
    # Don't forget the link action from the last slice back to the first!
    oldV = 0.0
    for i in range(Path.NumTimeSlices):
        if( i!=Path.NumTimeSlices-1):
            oldV += Path.PotentialAction(i,i+1)
        else:
            oldV += Path.PotentialAction(i,0)
    # Save a copy of the old path
    savePath = Path.beads.copy()
    # Now, create a random vector for displacement
    delta = 4.0*np.array([np.random.random()-0.5, np.random.random()-0.5, np.random.random()-0.5])
    # move all the time slices for randomly selected particle
    prt = np.random.randint(0,Path.NumParticles)
    for i in range(Path.NumTimeSlices):
        Path.beads[i,prt,0] += delta[0]
        Path.beads[i,prt,1] += delta[1]
        Path.beads[i,prt,2] += delta[2]
    # Compute the new potential action
    newV = 0.0
    for i in range(Path.NumTimeSlices):
        if( i!=Path.NumTimeSlices-1):
            newV += Path.PotentialAction(i,i+1)
        else:
            newV += Path.PotentialAction(i,0)
    # Accept or reject based on the change in potential action
    r = np.random.random()
    r = np.log(r)

    p = -(newV-oldV)
    if(p < r):
        #reset if rejecting
        for i in range(Path.NumTimeSlices):
            for k in range(3):
                Path.beads[i,prt,k] = savePath[i][prt][k]
        return False
    else:
        return True
    # Return True if you accept and False if you reject


#displacement move that moves 7 beads at a time
def BisectionMove(Path):

    Path.RelabelBeads()

    oldV = 0.0

    for i in range(8):
        oldV += Path.PotentialAction(i,i+1)

    oldK = Path.KineticAction(0,1) + Path.KineticAction(7,8)

    prt = np.random.randint(0,Path.NumParticles)
    disp = np.random.random(3)

    #disp from -1 to 1
    for i in range(3):
        disp[i] = (disp[i] - .5)*2
    
    #displace particles
    for i in range(1,8):
        Path.beads[i,prt,0] += disp[0]
        Path.beads[i,prt,1] += disp[1]
        Path.beads[i,prt,2] += disp[2]

    newV = 0.0

    for i in range(8):
        newV += Path.PotentialAction(i,i+1)

    newK = Path.KineticAction(0,1) + Path.KineticAction(7,8)

    r = np.random.random()
    r = np.log(r)

    p = -(newK+newV-oldK-oldV)

    #if not accepting, reset path
    if(p < r):
        for i in range(1,8):
            Path.beads[i,prt,0] -= disp[0]
            Path.beads[i,prt,1] -= disp[1]
            Path.beads[i,prt,2] -= disp[2]
        return False
    else:
        return True






class PathClass:
    def __init__(self,beads,tau,lam):
        self.tau=tau
        self.lam=lam
        self.beads=beads.copy()
        self.NumTimeSlices=len(beads)
        self.NumParticles=len(beads[0])
        print(self)

    def __str__(self):
        rep = "I have setup the path with a temperature of %6.4f and %d particles." % \
            (1.0/(self.tau*self.NumTimeSlices),self.NumParticles)
        return rep
    
    def SetCouplingConstant(self,c):
        self.c=c

    def SetPotential(self,externalPotentialFunction):
        self.VextHelper=externalPotentialFunction

    def Vee(self,slice):
        c = self.c
        sum = 0
        #add contribution from interaction btw electrons i and j
        for i in range(self.NumParticles-1):
            for j in range(i+1,self.NumParticles):
                ri = np.array([self.beads[slice][i][0], self.beads[slice][i][1], self.beads[slice][i][2]])
                rj = np.array([self.beads[slice][j][0], self.beads[slice][j][1], self.beads[slice][j][2]])
                rij = ri - rj
                r = math.sqrt(np.dot(rij,rij))
                if(r != 0):
                    sum += c/r
                else:
                    sum += c/.001

        return sum
    
    def Vext(self,R):
        return self.VextHelper(R)
    
    def KineticAction(self,slice1,slice2):
        
        tot = 0
        for i in range(self.NumParticles):
            
            c = [self.beads[slice1][i][0], self.beads[slice1][i][1], self.beads[slice1][i][2]]
            n = [self.beads[slice2][i][0], self.beads[slice2][i][1], self.beads[slice2][i][2]]
    
            current = np.array(c)
            next = np.array(n)

            tot += (np.dot(current,current) + np.dot(next,next) - 2*np.dot(current,next))

        return tot/(4*self.tau*self.lam)
    
    def PotentialAction(self,slice1,slice2):
        sum = 0
        #contribution from external potential
        for i in range(self.NumParticles):
            c = [self.beads[slice1][i][0], self.beads[slice1][i][1], self.beads[slice1][i][2]]
            n = [self.beads[slice2][i][0], self.beads[slice2][i][1], self.beads[slice2][i][2]]
            current = np.array(c)
            next = np.array(n)
            sum += self.Vext(current) + self.Vext(next)
        #electron-electron contribution
        sum += self.Vee(slice1)
        sum += self.Vee(slice2)
        return sum*self.tau/2
    
    def RelabelBeads(self):
        slicesToShift=np.random.randint(0,self.NumTimeSlices-1)
        l=list(range(slicesToShift,len(self.beads)))+list(range(0,slicesToShift))
        self.beads=self.beads[l].copy()


    def KineticEnergy(self):
        # computes kinetic energy
        KE=0.0
        for i in range(self.NumTimeSlices):
            if(i != self.NumTimeSlices-1):
                KE += self.KineticAction(i,i+1)
            else:
                KE += self.KineticAction(i,0)
        return KE/(self.NumTimeSlices+0.0)
    
    def PotentialEnergy(self):
        # computes potential energy
        PE=0.0
        return PE/(self.NumTimeSlices+0.0)
    
    def Energy(self):
        return self.PotentialEnergy()+self.KineticEnergy()
    

    @staticmethod
    def draw_beads_3d(ax,beads):
        """ draw all beads in 3D
        Inputs:
        ax: matplotlib.Axes3D object
        beads: 3D numpy array of shape (nslice,nptcl,ndim)
        Output:
        ptcls: a list of pairs of plot objects. There is ony entry for each particle. Each entry has two items: line representing the particle and text labeling the particle.
        Effect:
        draw all particles on ax """

        nslice,nptcl,ndim = beads.shape
        com = beads.mean(axis=0) # center of mass of each particle, used to label the particles only

        ptcls = []
        for iptcl in range(nptcl):
            mypos = beads[:,iptcl,:] # all time slices for particle iptcl
            pos = np.insert(mypos,0,mypos[-1],axis=0) # close beads

            line = ax.plot(pos[:,0],pos[:,1],pos[:,2],marker='o') # draw particle
            text = ax.text(com[iptcl,0],com[iptcl,1],com[iptcl,2],'ptcl %d' % iptcl,fontsize=20) # label particle
            ptcls.append( (line,text) )
        return ptcls
    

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
        self.hist = np.reshape(self.hist,(len(self.hist[0])))
        return
