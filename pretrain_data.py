
import pickle
import numpy as np
import pandas as pd


def pretrain_data():
    with open('predata.pkl', 'rb') as f:
        predata = pickle.load(f)

    # predata['data'].to_csv('liu_riaz_data.csv')
    # predata['clin'].loc[:, 'ID'] = predata['data'].index.values
    # predata['clin'].to_csv('liu_riaz_response.csv')
    # predata['liu_clin'].to_csv('liu_cohort_sel_samples.csv')
    # predata['riaz_clin'].to_csv('riaz_cohort_sel_samples.csv')

    data = predata['data']
    genetype = pd.read_csv('gene_type.csv')
    mrna_gene = data.columns.values[genetype.types.values == 'mrna']
    mut_gene = data.columns.values[genetype.types.values == 'mut']

    # mRNA
    mrna = pd.read_excel(io='David/RNA.xlsx', sheet_name='Sheet1', index_col=0)
    mrna = mrna.T
    mrna = mrna.loc[:, np.in1d(mrna.columns.values, mrna_gene)]
    add_mrna_gene = mrna_gene[~np.in1d(mrna_gene, mrna.columns.values)]
    add_mrna = pd.DataFrame(
        np.zeros((mrna.shape[0], len(add_mrna_gene))), index=mrna.index.values,
        columns=add_mrna_gene
    )
    mrna = pd.concat([mrna, add_mrna], axis=1)
    mrna = mrna.loc[:, mrna_gene]
    mrna.shape # 311

    # Variant_Classification
    # 454
    muta = pd.read_excel(io='David/mutation.xlsx', sheet_name='Sheet1')
    muta = muta.loc[muta.Variant_Classification.values != 'Silent', :]
    muta = muta.loc[
        muta.Variant_Classification.values != 'Nonsense_Mutation', :
    ]
    samps, genes = \
        muta.Tumor_Sample_Barcode.unique(), muta.Hugo_Symbol.unique()
    mut = pd.DataFrame(
        np.zeros((len(samps), len(genes))), index=samps, columns=genes
    )
    for n in mut.index.values:
        gs = muta.loc[muta.Tumor_Sample_Barcode.values == n, 'Hugo_Symbol']
        mut.loc[n, gs.unique()] = 1.

    mut = mut.loc[:, np.in1d(mut.columns.values, mut_gene)]
    add_mut_gene = mut_gene[~np.in1d(mut_gene, mut.columns.values)]
    add_mut = pd.DataFrame(
        np.zeros((mut.shape[0], len(add_mut_gene))), index=mut.index.values,
        columns=add_mut_gene
    )
    mut = pd.concat([mut, add_mut], axis=1)
    mut = mut.loc[:, mut_gene]

    clin = pd.read_excel(io='David/clinical.xlsx', sheet_name='Sheet1')
    clin = clin.loc[:, ['SUBJID', 'MAF_Tumor_ID', 'RNA_ID', 'ORR']]
    clin = clin.loc[clin.ORR.values != 'NE', :]

    mrna = pd.merge(
        mrna, clin.loc[:, ['SUBJID', 'RNA_ID']], left_index=True,
        right_on='RNA_ID'
    )
    mrna.index = mrna.SUBJID.values
    mrna = mrna.drop(columns=['SUBJID', 'RNA_ID'])

    mut = pd.merge(
        mut, clin.loc[:, ['SUBJID', 'MAF_Tumor_ID']], left_index=True,
        right_on='MAF_Tumor_ID'
    )
    mut.index = mut.SUBJID.values
    mut = mut.drop(columns=['SUBJID', 'MAF_Tumor_ID'])

    clin.index = clin.SUBJID.values
    cosamp = np.intersect1d(clin.index.values, mut.index.values)
    cosamp = np.intersect1d(cosamp, mrna.index.values)

    mut, mrna = mut.loc[cosamp, :], mrna.loc[cosamp, :]
    data = pd.concat([mut, mrna], axis=1)
    resp = clin.loc[cosamp, 'ORR'].str.contains('R').astype(int).values

    david_data = {'data': data, 'resp': resp, 'maps': predata['maps']}

    with open('pretrain_data.pkl', 'wb') as f:
        pickle.dump(david_data, f)




if __name__ == '__main__':
    pretrain_data()


