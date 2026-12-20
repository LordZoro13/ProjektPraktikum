import numpy as np
from scipy.integrate import solve_ivp
from numpy import cos, sin


class Bike:

    def __init__(
        self,
        w: float = 1.02,  # wheel base
        c: float = 0.08,  # Trail
        l: float = np.pi / 10,  # Winkel des Lenkers zur senkrechten (steer axis tilt)
        # Hinterrad
        rR: float = 0.3,  # Radius
        mR: float = 2,  # Masse
        IR=np.array([0.0603, 0.12]),  # Trägheitsmomente
        # Fahrradrahmen (rear Body and frame assembly)
        centerOfMassB=[0.3, -0.9],  # Massemittelpunkt
        mB: float = 85,
        IB=np.array([[9.2, 0, 2.4], [0, 11, 0], [2.4, 0, 2.8]]),  # Trägheitsmoment
        # Lenkapperatur
        centerOfMassH=[0.9, -0.7],
        mH: float = 4,
        IH=np.array([[0.05892, 0, -0.00756], [0, 0.06, 0], [-0.00756, 0, 0.00708]]),
        # Vorderrad
        rF: float = 0.35,
        mF: float = 3,
        IF=np.array([0.1405, 0.28]),
        g: float = 9.81,
    ):
        """
        Konstruktor der Klasse Bike, die das Whipple-Modell implementiert

        Achtung! Negative z-Werte zeigen nach oben, positive nach unten!

        Parameters
        ----------
        w : wheel base
        c : trail
        l : lambda, steer axis tilt in degree
        rR : radius rear wheel
        mR : mass rear wheel
        IR : (IRxx, IRyy) moments of Inertia rear wheel
        IRxx = IRzz (symmetric)
        rF : radius front wheel
        mF : mass front wheel
        IF : (IRxx, IRyy) moments of Inertia front wheel
        IFxx = IFzz (symmetric)
        centerOfMassB : [xB, zB] x and z positions of the center of mass of the body frame
        mB : mass of the body frame
        IB : array([[IBxx, 0, IBxz],
                    [0, IByy, 0],
                    [IBxz, 0, IBzz]])
            Matrix of moments of Inertia for the body frame
        centerOfMassH : [xH, zH] x and z positions of the center of mass of the handlebar and fork assembly
        mH : Mass of the handlebar and fork assembly
        IH : array([[IBxx, 0, IBxz],
                    [0, IByy, 0],
                    [IBxz, 0, IBzz]])
            Matrix of moments of Inertia for handlebar and fork assembly
        """

        self.w = w
        self.c = c
        self.l = l

        self.rR = rR
        self.mR = mR
        self.IR = IR

        self.xB, self.zB = centerOfMassB
        self.mB = mB
        self.IB = IB

        self.xH, self.zH = centerOfMassH
        self.mH = mH
        self.IH = IH

        self.rF = rF
        self.mF = mF
        self.IF = IF

        self.g = g

    #########################################
    # Implementierung des Whipple-Modells   #
    #########################################

    def calculate_matrices(self):
        """
        Berechnet die Trägheitsmatrizen aus den 25 Parametern, alle angaben in SI-Basiseinheiten
        Achtung! Negative z-Werte zeigen nach oben, positive nach unten!

        Parameters
        ----------
        w : wheel base
        c : trail
        l : lambda, steer axis tilt in degree
        rR : radius rear wheel
        mR : mass rear wheel
        IR : (IRxx, IRyy) moments of Inertia rear wheel
            IRxx = IRzz (symmetric)
        rF : radius front wheel
        mF : mass front wheel
        IF : (IRxx, IRyy) moments of Inertia front wheel
            IFxx = IFzz (symmetric)
        xB : x position center of mass of the body frame
        zB : z position center of mass of the body frame
        mB : mass of the body frame
        IB : array([[IBxx, 0, IBxz],
                    [0, IByy, 0],
                    [IBxz, 0, IBzz]])
            Matrix of moments of Inertia for the body frame
        xH :    x position center of mass of the handlebar and fork assembly
        zH :    z position center of mass of the handlebar and fork assembly
        mH :    Mass of the handlebar and fork assembly
        IH :    array([[IBxx, 0, IBxz],
                    [0, IByy, 0],
                    [IBxz, 0, IBzz]])
            Matrix of moments of Inertia for handlebar and fork assembly
        """

        w, c = self.w, self.c
        l = self.l

        rR, mR, IR = self.rR, self.mR, self.IR
        rF, mF, IF = self.rF, self.mF, self.IF

        xB, zB, mB, IB = self.xB, self.zB, self.mB, self.IB
        xH, zH, mH, IH = self.xH, self.zH, self.mH, self.IH

        # Berechnung Gesammtmasse
        mT = mR + mB + mH + mF

        # Berechnung Masseschwerpunkt des Gesamtfahrrades, x-und z-Achse
        # Achtung! z-Werte sind negativ!
        xT = (xB * mB + xH * mH + w * mF) / mT
        zT = (-rR * mR + zB * mB + zH * mH - rF * mF) / mT

        # Berechnung Trägheitsmomente des gesamten Fahrrads

        ITxx = (
            IR[0] + IB[0, 0] + IH[0, 0] + IF[0] + mR * rR**2 + mB * zB**2 + mH * zH**2 + mF * rF**2
        )

        ITxz = IB[0, 2] + IH[0, 2] - mB * xB * zB - mH * xH * zH + mF * w * rF

        # Erinnerung Räder sind symmetrisch: IRzz = IRxx, deshalb wird nur IRxx verwendet
        ITzz = IR[0] + IB[2, 2] + IH[2, 2] + IF[0] + mB * xB**2 + mH * xH**2 + mF * w**2

        # Berechnung Masseschwerpunkt front assembly + Vorderrad
        mA = mH + mF
        xA = (xH * mH + w * mF) / mA
        zA = (zH * mH - rF * mF) / mA

        # Trägheitsmomente front Assembly + Vorderrad
        IAxx = IH[0, 0] + IF[0] + mH * (zH - zA) ** 2 + mF * (rF + zA) ** 2
        IAxz = IH[0, 2] - mH * (xH - xA) * (zH - zA) + mF * (w - xA) * (rF + zA)
        IAzz = IH[2, 2] + IF[0] + mH * (xH - xA) ** 2 + mF * (w - xA) ** 2

        # Berechnung des Einflusses vom Trail

        uA = (xA - w - c) * cos(l) - zA * sin(l)

        IAll = mA * uA**2 + IAxx * sin(l) ** 2 + 2 * IAxz * sin(l) * cos(l) + IAzz * cos(l) ** 2
        IAlx = -mA * uA * zA + IAxx * sin(l) + IAxz * cos(l)
        IAlz = mA * uA * xA + IAxz * sin(l) + IAzz * cos(l)

        mu = cos(l) * c / w

        SR = IR[1] / rR
        SF = IF[1] / rF
        ST = SR + SF

        SA = mA * uA + mu * mT * xT

        # note: Symmetrisch
        M = np.array(
            [[ITxx, IAlx + mu * ITxz], [IAlx + mu * ITxz, IAll + 2 * mu * IAlz + ITzz * mu**2]]
        )

        # note: Symmetrisch
        K0 = np.array([[mT * zT, -SA], [-SA, -SA * sin(l)]])

        # note: Nicht-symmetrisch
        K2 = np.array([[0, (ST - mT * zT) * cos(l) / w], [0, cos(l) * (SA + SF * sin(l)) / w]])

        C = np.array(
            [
                [0, mu * ST + SF * cos(l) + cos(l) * ITxz / w - mu * mT * zT],
                [-(mu * ST + SF * cos(l)), cos(l) * IAlz / w + mu * (SA + cos(l) * ITzz / w)],
            ]
        )

        self.M, self.K0, self.K2, self.C = M, K0, K2, C

        return M, K0, K2, C

    def equation_of_motion(self, t, y):
        """
        Definition des Whipplemodells zur Simulation der Dynamik eines Fahrrades

        y=(phi, delta, dotphi, dotdelta)
        """

        M, K0, K2, C = self.M, self.K0, self.K2, self.C
        g = self.g
        v = self.v

        q = np.array(y[0:2])
        dotq = np.array(y[2:4])

        # print(q)

        Minv = np.linalg.inv(M)
        ddotq = -Minv @ (v * (C @ dotq) + (g * K0 + v**2 * K2) @ q)

        return np.concatenate([dotq, ddotq])

    def eigenvalue(self, v):

        M, K0, K2, C = self.M, self.K0, self.K2, self.C
        g = self.g

        I = np.eye(2)

        Minv = np.linalg.inv(M)
        Matrix = np.block([[-(Minv @ C) * v, -Minv @ (K0 * g + K2 * v**2)], [I, np.zeros((2, 2))]])

        return np.linalg.eigvals(Matrix)

    def simulate(self, v, initial_conditions, t_max, steps):

        self.calculate_matrices()

        self.v = v

        t = np.linspace(0, t_max, steps)

        sol = solve_ivp(self.equation_of_motion, (0, np.max(t)), initial_conditions, t_eval=t)

        return sol

    def calculate_eigenvalues(self, v_min, v_max, steps):
        self.calculate_matrices()

        v = np.linspace(v_min, v_max, steps)

        eigenvalues = np.zeros(shape=(steps, 4), dtype=complex)

        for i in range(steps):
            eigenvalues[i] = self.eigenvalue(v[i])
            eigenvalues[i] = eigenvalues[i][np.argsort(eigenvalues[i])]

        return [eigenvalues, v]
