import numpy as np
from numpy import cos, sin, pi

def steiner(ISP, m, a):
    a_len = np.linalg.norm(a)
    I = np.identity(3)

    for i in range(3):
        for j in range(i, 3, 2):
            I[i, j] = ISP[i, j] + m * ((i == j) * a_len - a[i] * a[j])
    I[2, 0] = I[0, 2]
    return I


def inertiaB(m_arr, l_arr, a_arr):
    # Da Iyy nicht benötigt wird, wird auf dessen Berechnung verzichtet


    l1, l2, l3, lSR, lAchse, rGewicht, aGewichtAchse = l_arr # Minimalbesetzung: l1, l2, lSR

    m1, m2, m3, mSR, mController, mAchse, mGabel, mGewicht, mGewichtAchse = m_arr    # Minimalbesetzung: m1, mController, m2, mSR

    a1,a2,a3,aSR,aController= a_arr 

    # Bauteil (1)
    I1zz_SP = m1 / 12 * l1**2
    a1_len = np.linalg.norm(a1)
    I1xx = m1 * (a1_len**2 - a1[0] ** 2)
    I1xz = m1 * (-a1[0] * a1[2])
    I1zz = I1zz_SP + m1 * (a1_len**2 - a1[2] ** 2)

    # Steuerrohr
    ISRzz_SP = mSR / 12 * lSR**2
    aSR_len = np.linalg.norm(a1)
    ISRxx = mSR * (aSR_len**2 - aSR[0] ** 2)
    ISRxz = mSR * (-aSR[0] * aSR[2])
    ISRzz = ISRzz_SP + mSR * (aSR_len**2 - aSR[2] ** 2)

    # Controller in der Mitte des Alu-Profils
    aController_len = np.linalg.norm(aController)
    Icxx = mController * (aController_len**2 - aController[0] ** 2)
    Iczz = mController * (aController_len**2 - aController[2] ** 2)
    Icxz = mController * (-aController[0] * aController[2])

    # Bauteil (2)
    a2_len = np.linalg.norm(a2)
    I2xx_SP = m2 / 12 * l2**2
    I2xx = I2xx_SP + m2 * (a2_len**2 - a2[0] ** 2)
    I2xz = -a2[0] * a2[2] * m2
    I2zz = m2 * (a2_len**2 - a2[2] ** 2)

    I1 = np.array([[I1xx, 0, I1xz], [0, 0, 0], [I1xz, 0, I1zz]])
    I2 = np.array([[I2xx, 0, I2xz], [0, 0, 0], [I2xz, 0, I2zz]])
    IController = np.array([[Icxx, 0, Icxz], [0, 0, 0], [Icxz, 0, Iczz]])
    return I1 + I2 + IController


def inertia_cylinder(m, r, l):
    Ixx = 3 * r**2 + l**2
    Iyy = Ixx
    Izz = 6 * r**2
    I = np.array([[Ixx, 0, 0], [0, Iyy, 0], [0, 0, Izz]]) * m / 12
    return I


def calculate_bike_geometry_old(m_arr, l_arr, l, h_Hinterachse, h_Vorderachse, h3_Oberkante, create_plot: bool = False):

    l1, l2, l3, lSR, lAchse, rGewicht, aGewchtAchse = l_arr

    m1, m2, m3, mSR, mController, mAchse, mGabel, mGewicht, mGewichtAchse = m_arr

    m1_ges = m1 + mController

    # Berechne Massemittelpunkt und relative entfernung zum Massemittelpunkt Vektoren als (x,z)

    d_Profile = 45e-3

    neigungFahrrad = np.arcsin((h_Vorderachse - h_Hinterachse) / 315e-3)  # ~0.909°

    #  Für Bauteil (1)
    r1_anfang = np.array([-d_Profile / 2, 0, -(h_Hinterachse - d_Profile / 2)])
    r1_ende = r1_anfang + l1 * np.array([cos(neigungFahrrad), 0, -sin(neigungFahrrad)])
    r1_SP = (r1_anfang + r1_ende) / 2

    # Für das Steuerrohr
    rSR_ende = np.array([(315e-3-225.5e-3)+l1 - d_Profile / 2, 0, -(h_Vorderachse - d_Profile / 2)])
    rSR_SP = (r1_ende + rSR_ende) / 2

    # Für Bauteil (2)
    h2_oben = h_Hinterachse - d_Profile

    r2_anfang = np.array([0, 0, -h2_oben])
    r2_ende = np.array([0, 0, -(h2_oben - l2)])
    r2_SP = np.array([0, 0, -(h2_oben - l2 / 2)])

    # für Bauteil (3)

    r3_SP = np.array([0, 0, -(h3_Oberkante - l3 / 2)])

    # Schwerpunkt des Rahmens
    M = m1_ges + m2 + m3 + mSR+ mGewicht

    rB = (m1_ges * r1_SP + m2 * r2_SP + m3 * r3_SP + mSR * rSR_SP + mGewicht*rGewicht) / M

    a1 = r1_SP - rB
    a2 = r2_SP - rB
    a3 = r3_SP - rB
    aSR = rSR_SP - rB

    # Schwerpunkt der Lenkachse
    rAchse_start = np.array([-d_Profile / 2, 0, -(h_Hinterachse + 0.5e-3)]) + ((265.5e-3-225.5e-3)+l1) * np.array(
        [cos(neigungFahrrad), 0, -sin(neigungFahrrad)]
    )
    rAchse_ende = rAchse_start + lAchse * np.array([sin(l), 0, cos(l)])
    rAchse_SP = (rAchse_start + rAchse_ende) / 2


    # Schwerpunkt Gabel
    rGabel_SP = rAchse_ende + np.array(
        [
            [-cos(l), 0, sin(l)],
            [0, 1, 0],
            [sin(l), 0, cos(l)],
        ]
    ) @ np.array([0.0206, 0, 0.045])


    #Schwerpunkt des Zusatzgewichtes
    rGewichtAchse_SP = rAchse_SP + np.array(
        [
            [cos(l), 0, sin(l)],
            [0, 1, 0],
            [-sin(l), 0, cos(l)],
        ]
    ) @ aGewchtAchse

    rH = (mAchse * rAchse_SP + mGabel * rGabel_SP + mGewichtAchse*rGewichtAchse_SP) / (mAchse + mGabel+mGewichtAchse)


    if(create_plot):
        import matplotlib.pyplot as plt
        # Darstellung des Fahrrads
        rController = a1 + np.array([50e-3,0,-45e-3/2]) + rB

        fig, ax = plt.subplots()
        arr = np.array([r1_anfang,r1_ende,r1_SP,r2_anfang,r2_ende,r2_SP,rSR_SP,rSR_ende,rGewicht,rGewichtAchse_SP])
        plt.errorbar(arr[:,0],-arr[:,2],d_Profile / 2,d_Profile / 2)
        plt.scatter(0,0.06, color= 'red')
        plt.scatter(0,0.00, color= 'red')
        plt.scatter(339.5e-3,0.06, color= 'red')
        plt.scatter(339.5e-3,0.00, color= 'red')

        sp = np.array([rGabel_SP,rAchse_SP,rH,rB,rController])
        plt.scatter(sp[:,0],-sp[:,2], zorder=2, color = 'green', label = "Schwerpunkte")

        achse = np.array([rAchse_start,rAchse_ende])
        plt.plot(achse[:,0],-achse[:,2], linewidth = 8,zorder=0)

        circ1 =plt.Circle((0,0.06),0.06, color = 'r')
        circ2 =plt.Circle((339.5e-3-225.5e-3+l1,0.06),0.06, color = 'r')
        ax.add_patch(circ1)
        ax.add_patch(circ2)

        plt.ylim(top= 0.4)
        plt.xlim(right = 0.4)
        plt.legend()
        plt.show()

    return rB, a1, a2, a3, aSR, rH

def calculate_bike_geometry(m_arr,l_arr,l, h_Hinterachse,h_Vorderachse,h3_Oberkante, neigungFahrrad = 0, create_plot: bool = False):

    d_Profile = 45e-3

    l1, l2, l3, lSR, lAchse, rGewicht, aGewichtAchse = l_arr

    m1, m2, m3, mSR, mController, mAchse, mGabel, mGewicht, mGewichtAchse = m_arr
    
    # Berechne Massemittelpunkt und relative entfernung zum Massemittelpunkt Vektoren als (x,z)

    

    #neigungFahrrad = np.arcsin((h_Vorderachse - h_Hinterachse) / (l1+lSR))  # ~0.909°

    #  Für Bauteil (1)
    r1_anfang = np.array([-d_Profile / 2, 0, -(h_Hinterachse - d_Profile / 2)])
    r1_ende = r1_anfang + np.array([l1, 0, 0])
    r1_SP = (r1_anfang + r1_ende) / 2


    # Für das Steuerrohr
    rSR_ende = np.array([l1+lSR - d_Profile / 2, 0, -(h_Hinterachse - d_Profile / 2)])
    rSR_SP = (r1_ende + rSR_ende) / 2

    # Für Bauteil (2)
    h2_oben = h_Hinterachse - d_Profile

    r2_anfang = np.array([0, 0, -h2_oben])
    r2_ende = np.array([0, 0, -(h2_oben - l2)])
    r2_SP = np.array([0, 0, -(h2_oben - l2 / 2)])

    # für Bauteil (3)

    r3_SP = np.array([0, 0, -(h3_Oberkante - l3 / 2)])

    # Controller
    rController = r1_SP + np.array([50e-3,0,-45e-3/2])

    # Schwerpunkt des Rahmens
    M = m1 + m2 + m3 + mSR+ mController+mGewicht

    rB = (m1 * r1_SP + m2 * r2_SP + m3 * r3_SP + mSR * rSR_SP + mController*rController + mGewicht*rGewicht) / M

    a1 = r1_SP - rB
    a2 = r2_SP - rB
    a3 = r3_SP - rB
    aSR = rSR_SP - rB

    # Schwerpunkt der Lenkachse
    rAchse_start = np.array([-d_Profile / 2+ ((265.5e-3-225.5e-3)+l1) , 0, -(h_Vorderachse + 0.5e-3)]) + (h_Vorderachse-316e-3)*np.array([sin(l),0,cos(l)])


    rAchse_ende = rAchse_start + lAchse * np.array([sin(l), 0, cos(l)])
    rAchse_SP = (rAchse_start + rAchse_ende) / 2


    # Schwerpunkt Gabel
    rGabel_SP = rAchse_ende + np.array(
        [
            [-cos(l), 0, sin(l)],
            [0, 1, 0],
            [sin(l), 0, cos(l)],
        ]
    ) @ np.array([0.0206, 0, 0.045])


    #Schwerpunkt des Zusatzgewichtes
    rGewichtAchse_SP = rAchse_SP + np.array(
        [
            [cos(l), 0, sin(l)],
            [0, 1, 0],
            [-sin(l), 0, cos(l)],
        ]
    ) @ aGewichtAchse

    rH = (mAchse * rAchse_SP + mGabel * rGabel_SP + mGewichtAchse*rGewichtAchse_SP) / (mAchse + mGabel+mGewichtAchse)

    if(neigungFahrrad != 0):
        rotation = np.array([[cos(neigungFahrrad),0,sin(neigungFahrrad)],[0,1,0],[-sin(neigungFahrrad),0,cos(neigungFahrrad)]])

        r1_anfang = rotation @ r1_anfang
        r1_ende = rotation @ r1_ende
        r1_SP = rotation @ r1_SP
    
        # Für das Steuerrohr
        rSR_ende =rotation @ rSR_ende
        rSR_SP = rotation @ rSR_SP
    
        # Für Bauteil (2)
        r2_anfang = rotation @ r2_anfang
        r2_ende = rotation @ r2_ende
        r2_SP = rotation @ r2_SP
    
        # für Bauteil (3)
        r3_SP = rotation @ r3_SP

        #Für Controller
        rController = rotation @ rController
    
        #Für Rahmen insgesamt
        rB = rotation @ rB

        # zum Schwerpunkt
        a1 = rotation @ a1
        a2 = rotation @ a2
        a3 = rotation @ a3 
        aSR = rotation @ aSR
        
        # Schwerpunkt der Lenkachse
        rAchse_start =rotation @ rAchse_start
        rAchse_ende = rotation @ rAchse_ende
        rAchse_SP = rotation @ rAchse_SP
    
        # Schwerpunkt Gabel
        rGabel_SP = rotation @ rGabel_SP
    
        #Schwerpunkt des Zusatzgewichtes
        rGewichtAchse_SP = rotation @ rGewichtAchse_SP
        rGewicht = rotation @ rGewicht

        # Lenker Insgesamt
        rH = rotation @ rH


    if(create_plot):
        import matplotlib.pyplot as plt
        # Darstellung des Fahrrads
        fig, ax = plt.subplots()
        arr = np.array([r1_anfang,r1_ende,r1_SP,r2_anfang,r2_ende,r2_SP,rSR_SP,rSR_ende,rGewicht,rGewichtAchse_SP])
        plt.errorbar(arr[:,0],-arr[:,2],d_Profile / 2,d_Profile / 2)
        plt.scatter(0,0.06, color= 'red')
        plt.scatter(0,0.00, color= 'red')
        plt.scatter(339.5e-3,0.06, color= 'red')
        plt.scatter(339.5e-3,0.00, color= 'red')

        sp = np.array([rGabel_SP,rAchse_SP,rH,rB,rController])
        plt.scatter(sp[:,0],-sp[:,2], zorder=2, color = 'green', label = "Schwerpunkte")

        achse = np.array([rAchse_start,rAchse_ende])
        plt.plot(achse[:,0],-achse[:,2], linewidth = 8,zorder=0)

        circ1 =plt.Circle((0,0.06),0.06, color = 'r')
        circ2 =plt.Circle((339.5e-3-225.5e-3+l1 +(h_Vorderachse-316e-3)*np.tan(l+neigungFahrrad),0.06),0.06, color = 'r')
        ax.add_patch(circ1)
        ax.add_patch(circ2)

        plt.ylim(top= 0.4)
        plt.xlim(right = 0.4)
        plt.legend()
        plt.show()

    return rB, a1, a2, a3, aSR, rH


