
import pickle
import numpy as np
import pandas as pd

from copy import deepcopy



def riaz():
    mrna = pd.read_csv('Riaz/mRNA_tpm.csv', index_col=0)
    mrna = mrna.T
    mrna = mrna.loc[mrna.index.str.contains('Pre'), :]
    mrna.index = [x.split('_Pre_')[0] for x in mrna.index.values]

    muta = pd.read_excel(io='Riaz/mutation.xlsx', sheet_name='Sheet1')
    samps, genes = muta.Patient.unique(), muta.loc[:, 'Hugo Symbol'].unique()
    mut = pd.DataFrame(
        np.zeros((len(samps), len(genes))), index=samps, columns=genes
    )
    for n in mut.index.values:
        gs = muta.loc[muta.Patient.values == n, 'Hugo Symbol'].unique()
        mut.loc[n, gs] = 1.

    clin = pd.read_csv('Riaz/clinical.csv', index_col=0)
    clin = clin.loc[:, [
        'Cohort', 'Response', 'Dead', 'Time to Death\n(weeks)', 'Subtype'
    ]]
    clin = clin.loc[clin.Response.values != 'NE', :]
    clin = clin.rename(columns={'Time to Death\n(weeks)': 'OS'})
    clin.loc[:, 'Dead'] = clin.Dead.astype(int).values
    clin.loc[:, 'OS'] = clin.OS.values * 7 / 30

    cosamp = np.intersect1d(mrna.index.values, mut.index.values)
    cosamp = np.intersect1d(cosamp, clin.index.values)

    clin = clin.loc[cosamp, :]
    mrna = mrna.loc[cosamp, :]
    mut = mut.loc[cosamp, :]
    return clin, mrna, mut



def liu():
    clin = pd.read_csv('Liu/clinical.csv', index_col=0)
    clin = clin.loc[clin.monthsBiopsyPreTx.values >= 0, :]
    clin = clin.loc[
        :, ['BR', 'PFS', 'OS', 'progressed', 'dead', 'Primary_Type']
    ]

    mrna = pd.read_csv('Liu/mRNA.txt', sep='\t', index_col=0)

    muta = pd.read_excel(io='Liu/mutation.xlsx', sheet_name='Sheet1')
    muta = muta.loc[muta.Variant_Classification.values != 'Silent', :]
    muta = muta.loc[
        muta.Variant_Classification.values != 'Nonsense_Mutation', :
    ]
    samps, genes = muta.Patient.unique(), muta.Hugo_Symbol.unique()
    mut = pd.DataFrame(
        np.zeros((len(samps), len(genes))), index=samps, columns=genes
    )
    for n in mut.index.values:
        gs = muta.loc[muta.Patient.values == n, 'Hugo_Symbol'].unique()
        mut.loc[n, gs] = 1.

    cosamp = np.intersect1d(clin.index.values, mrna.index.values)
    cosamp = np.intersect1d(cosamp, mut.index.values)

    mut = mut.loc[cosamp, :]
    mrna = mrna.loc[cosamp, :]
    clin = clin.loc[cosamp, :]

    return clin, mrna, mut



def max_min_scale(x):
    return (x - x.min()) / (x.max() - x.min())



def predata():
    riaz_clin, riaz_mrna, riaz_mut = riaz()
    liu_clin, liu_mrna, liu_mut = liu()
    gene2pc = pd.read_csv('reactome/gene2pc.csv', index_col=0)
    gene2pc = gene2pc.loc[~gene2pc.index.isna(), :]

    comut = np.intersect1d(liu_mut.columns.values, riaz_mut.columns.values)
    comut = np.intersect1d(comut, gene2pc.index.values)
    liu_mut, riaz_mut = liu_mut.loc[:, comut], riaz_mut.loc[:, comut]
    riaz_ratio = riaz_mut.sum(axis=0) / riaz_mut.shape[0]
    riaz_mut = riaz_mut.loc[:, riaz_ratio.values > 0.02]
    liu_ratio = liu_mut.sum(axis=0) / liu_mut.shape[0]
    liu_mut = liu_mut.loc[:, liu_ratio.values > 0.02]
    comut = np.intersect1d(liu_mut.columns.values, riaz_mut.columns.values)
    liu_mut, riaz_mut = liu_mut.loc[:, comut], riaz_mut.loc[:, comut]
    print(liu_mut.shape[1])

    comrna = np.intersect1d(riaz_mrna.columns.values, liu_mrna.columns.values)
    comrna = np.intersect1d(comrna, gene2pc.index.values)
    liu_mrna, riaz_mrna = liu_mrna.loc[:, comrna], riaz_mrna.loc[:, comrna]
    riaz_mrna = riaz_mrna.loc[:, riaz_mrna.std(axis=0).values > 15.]
    riaz_mrna = riaz_mrna.loc[:, riaz_mrna.mean(axis=0).values > 15.]
    liu_mrna = liu_mrna.loc[:, liu_mrna.std(axis=0).values > 15.]
    liu_mrna = liu_mrna.loc[:, liu_mrna.mean(axis=0).values > 15.]
    comrna = np.intersect1d(liu_mrna.columns.values, riaz_mrna.columns.values)
    riaz_mrna, liu_mrna = riaz_mrna.loc[:, comrna], liu_mrna.loc[:, comrna]
    liu_mrna = liu_mrna.apply(max_min_scale, axis=0)
    riaz_mrna = riaz_mrna.apply(max_min_scale, axis=0)
    print(liu_mrna.shape[1])

    riaz_data = pd.concat([riaz_mut, riaz_mrna], axis=1)
    liu_data = pd.concat([liu_mut, liu_mrna], axis=1)
    assert (riaz_data.columns.values == liu_data.columns.values).all()

    cogene = np.intersect1d(liu_data.columns.unique(), gene2pc.index.values)
    gene2pc = gene2pc.loc[cogene, :]
    gene2pc = gene2pc.loc[:, gene2pc.sum(axis=0) != 0]

    input2gene = pd.DataFrame(
        np.zeros((liu_data.shape[1], len(cogene))),
        index=liu_data.columns.values, columns=gene2pc.index.values
    )
    for n in input2gene.index.values:
        input2gene.loc[n, n] = 1.

    # input2gene2 = deepcopy(input2gene)
    # input2gene2.index.values[:liu_mut.shape[1]] = input2gene2.index.values[:liu_mut.shape[1]] + "_mutation"
    # input2gene2.index.values[liu_mut.shape[1]:] = input2gene2.index.values[liu_mut.shape[1]:] + "_mrna"
    # input2gene2.to_csv('reactome/supp_input2gene.csv')
    # gene2pc.to_csv('reactome/supp_gene2pc.csv')

    pc2pb = pd.read_csv('reactome/pc2pb.csv', index_col=0)
    copc = np.intersect1d(gene2pc.columns.values, pc2pb.index.values)
    gene2pc = gene2pc.loc[:, copc]
    pc2pb = pc2pb.loc[copc, :]
    pc2pb = pc2pb.loc[:, pc2pb.sum(axis=0) != 0]
    # pc2pb.to_csv('reactome/supp_pc2pb.csv')

    assert (liu_data.columns.values == input2gene.index.values).all()
    assert (input2gene.columns.values == gene2pc.index.values).all()
    assert (gene2pc.columns.values == pc2pb.index.values).all()
    maps = [input2gene, gene2pc, pc2pb]

    data = pd.concat([liu_data, riaz_data])
    liu_resp = [any([n == 'CR', n == 'PR']) for n in liu_clin.BR.values]
    riaz_resp = [
        any([n == 'CR', n == 'PR']) for n in riaz_clin.Response.values
    ]

    clin = pd.DataFrame({
        'dataset': ['d1'] * liu_clin.shape[0] + ['d2'] * riaz_clin.shape[0],
        'resp': liu_resp + riaz_resp
    })

    pre_data = {
        'data': data, 'clin': clin, 'maps': maps,
        'liu_clin': liu_clin, 'riaz_clin': riaz_clin
    }
    with open('predata.pkl', 'wb') as f:
        pickle.dump(pre_data, f)



if __name__ == '__main__':
    predata()
